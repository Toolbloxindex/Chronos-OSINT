"""Private Chronos analysis shared by the website, CLI and public test runs."""
from __future__ import annotations

import json
from pathlib import Path
from time import monotonic

import numpy as np

from archive import DEFAULT, EUROPE, NORTH_AMERICA, GROUPS, GRIDS, nominal
from bank import parse_day, utc
from bundle import corrections
from capture import Cancelled, FS, decode, describe
from grids import DATA
import accelerator
import hum
import light
import retrieve
from traces import WeakSignal, rounded
import verdict

VERSION = '2.0'
BASE = Path(__file__).resolve().parents[1]
SOURCES = {
    'gb': 'C. Hodges, OpenENF. Supported by National Energy SO Open Data.',
    'de': ('C. Hodges, OpenENF · Nikoltchovska et al. · Energy-Charts.info, Fraunhofer ISE'
           ' · Rydin Gorjão et al. · Thiesen et al., WETI.'),
    'nordic': 'Fingrid open data · Nikoltchovska et al.',
    'ie': 'University College Dublin · Open Access Power-Grid Frequency Database.',
    'mx': ('Á. Benediktsdóttir et al., Acoculco field survey, doi:10.5281/zenodo.3802051, '
           'CC BY 4.0. Experimental 60 Hz estimates from electric fields.'),
    'kr': 'Han et al., IEEE Signal Processing Letters, 2022.',
    **{g:'University of Tennessee FNET/GridEye · historical plots processed by nate-griff/enf. '
         'Axis corrected. Approximate capture times.' for g in NORTH_AMERICA},
}
CAVEAT = ('Experimental estimate of the file start. Missing references, editing, '
          'recorder drift and unrelated tones can produce false matches. '
          'This result cannot authenticate a recording.')


def parse_options(options):
    if not isinstance(options, dict):
        raise ValueError('Invalid search options.')
    grid = options.get('grid', 'eu')
    mode = options.get('mode', 'auto')
    seconds = options.get('seconds', 180)
    offset = options.get('offset', 0)
    begin, end = options.get('from') or '', options.get('to') or ''
    if grid not in (*GROUPS, *GRIDS) or mode not in ('auto', 'audio', 'video'):
        raise ValueError('Choose an available grid and signal source.')
    if type(offset) is not int or type(seconds) is not int or not (0 <= offset < 86400 and 8 <= seconds <= 900):
        raise ValueError('Use a start within a day and a length of 8 to 900 seconds.')
    if not isinstance(begin, str) or not isinstance(end, str):
        raise ValueError('Invalid date range.')
    try:
        a, b = parse_day(begin), parse_day(end)
    except ValueError:
        raise ValueError('Use dates in the form YYYY-MM-DD.') from None
    if a is not None and b is not None and b < a:
        raise ValueError('The end date must be on or after the start date.')
    return {'grid': grid, 'mode': mode, 'seconds': seconds, 'offset': offset,
            'from': begin, 'to': end}


def stamp(epoch, approximate=False):
    # A display resolution of one second avoids implying subsecond precision.
    if approximate:
        return utc(round(float(epoch)/60)*60).isoformat(timespec='minutes').replace('+00:00', 'Z')
    return utc(round(float(epoch))).isoformat().replace('+00:00', 'Z')


def measure(x=None, frames=None, hz=50, mode='auto', cancel=None, progress=None):
    """Produce anonymous signals. Only relative time is accepted here."""
    readings, skipped = {}, {}
    streams = [('audio', x), ('video', frames)]
    for kind, data in streams:
        if data is None or mode not in ('auto', kind):
            continue
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if progress:
            progress(kind)
        try:
            q = hum.estimate(data, hz) if kind == 'audio' else light.estimate(*data, hz)
            if np.std(q.y[5:-5]) < .02:
                raise WeakSignal('No useful change in the measured frequency.')
            readings[kind] = q
        except WeakSignal as exc:
            skipped[kind] = str(exc)
        except (FloatingPointError, np.linalg.LinAlgError):
            skipped[kind] = 'Unstable signal. Try a different section.'
    v = readings.get('video')
    if ('audio' in readings and v is not None and v.relative and hz == 60
            and 10 <= v.seconds <= 60 and (x.ndim == 1 or x.shape[1] <= 4)
            and len(x) >= FS*(v.start+v.seconds)):
        # A weak hum may separate two otherwise similar light trajectories.
        # Keep this observation separate from either single-channel score.
        v.cross_check = hum.cross_observation(x[v.start*FS:(v.start+v.seconds)*FS], hz, v.y)
    return readings, skipped


def approximate(grid, epoch, trace, clock=None):
    if grid == 'mx' or grid in NORTH_AMERICA:
        return True
    first = epoch+trace.start
    return grid=='de' and clock is not None and any(
        c['start'] < first+trace.seconds and c['end'] > first for c in clock)


def compact(match, offset, curves=False, clock=None):
    p, s = match['plan'], match['stats']

    def format_time(g, epoch):
        return stamp(epoch-offset, approximate(g,epoch,p.trace,clock))

    stats = {k: (list(map(lambda x: rounded(x, 4), v)) if isinstance(v, list)
                 else rounded(v, 5) if v is not None else None) for k, v in s.items()}
    factor = match.get('support_fraction',.70) if match.get('corroborated') else 1.
    row = dict(kind=match['kind'], grid=match['grid'], eligible_starts=int(match['count']),
               leading_start_utc=format_time(match['grid'], match['start']), passed=bool(match['accepted']),
               reasons=match['reasons'], checks=stats, required_gap=rounded(factor*match['required'], 3),
               required_tail_gap=rounded(factor*match['required_tail'], 3),
               method=p.trace.info['method'], relative=p.trace.relative, reference_step_s=1/p.rate,
               corroborated=bool(match.get('corroborated')),
               excerpt_start=offset+p.trace.start, seconds=p.trace.seconds)
    if match.get('corroborated'):
        row['gap_reduction_pct'] = int(round(100*(1.-factor)))
    if 'rapid_margin' in s:
        row['rapid_check'] = verdict.rapid_supported(match)
    if 'carrier_support' in s:
        row['regional_carrier_check'] = verdict.carrier_supported(match)
    if 'wide_support' in s:
        row['distant_carrier_check'] = verdict.wide_supported(match)
    if 'initial_gap' in s:
        row['multiline_check'] = verdict.multiline_supported(match)
    if 'rotation_gap' in s:
        row['method'] = 'Moving light phase comparison'
    if curves:
        step = max(1, int(np.ceil(len(p.values)/900)))
        row.update(
            alternatives=[dict(grid=g, start_utc=format_time(g,t), score_gap=rounded(d, 4))
                          for g, t, d in match['alternatives']],
            plot=dict(step=step/p.rate, start=rounded(offset+p.delay, 3),
                      measured=np.round(match['query'][::step].astype(float), 4).tolist(),
                      reference=np.round(match['reference'][::step].astype(float), 4).tolist()))
    return row


def compare(readings, options, root=DEFAULT, cancel=None, progress=None, exhaustive=False):
    """Query the chosen archives. Weak detections can be searched for audits."""
    options = parse_options(options)
    grid = options['grid']
    grids = GROUPS.get(grid, (grid,))
    begin, end = parse_day(options['from']), parse_day(options['to'])
    if end is not None:
        end += 86400
    active = {k: t for k, t in readings.items() if exhaustive or t.quality >= verdict.SEARCH_QUALITY}
    qs, av = verdict.queries(active)
    tables, sparse = {}, {}
    counts = {}
    try:
        for i, g in enumerate(grids):
            if not qs:
                break
            if cancel is not None and cancel.is_set():
                raise Cancelled()

            def advance(fraction):
                if progress:
                    progress(g, (i+fraction)/len(grids))

            advance(0)
            tables[g] = retrieve.search_grid(qs, g, root, begin, end, cancel=cancel,
                                             progress=advance, sparse=sparse)
            counts[g] = {k: int(t.count) for k, t in tables[g].items()}
    finally:
        accelerator.clear()
    report = verdict.across_rates(tables, sparse)
    if not qs:
        report['reasons'] = [verdict.WEAK]
    best, ok = report['best'], bool(report['accepted'])
    offset = options['offset']
    candidates = {}
    if best:
        clock = corrections(root) if 'de' in grids else None
        for kind, match in report['matches'].items():
            candidates[kind] = compact(match, offset, curves=True, clock=clock)
    decision = dict(verdict='candidate' if ok else 'insufficient',
                    reasons=report['reasons'], independent_agreement=report['agreement'])
    if best:
        key = best['plan'].trace.kind
        eligible = sum(c.get(key, 0) for c in counts.values())
        if key in sparse:
            eligible += sparse[key].count
        decision.update(leading_channel=best['kind'], eligible_starts=int(eligible),
                        reference_step_s=1/best['plan'].rate)
    if ok:
        first = best['start']+best['plan'].trace.start
        result = candidates[best['kind']]['leading_start_utc']
        corrected = approximate(best['grid'],best['start'],best['plan'].trace,clock)
        decision.update(candidate_start_utc=result, grid=best['grid'],
                        matched_excerpt_utc=stamp(first, corrected),
                        time_resolution='minute' if corrected else 'second')
        if best['grid'] == 'mx':
            decision['clock_note'] = ('Acoculco field recorder timestamps are approximate. '
                                      'The absolute clock has not been independently verified.')
        elif best['grid'] in NORTH_AMERICA:
            decision['clock_note'] = ('These North American readings came from archived gauge plots. '
                                      'The plot capture clock is approximate and could differ by minutes or more.')
        elif corrected:
            decision['clock_note'] = ('The Flensburg reference clock was estimated from nearby grid records. '
                                      'The time is approximate and could differ by minutes or more.')
    credits = {grid:SOURCES[grid] for grid in grids}
    return dict(decision=decision, channels=candidates, starts_by_grid=counts, reference_credits=credits,
                four_second_starts={k: int(t.count) for k, t in sparse.items()},
                audio_video_correlation=rounded(av, 4) if av is not None else None)


def track_status(media, mode, readings, skipped, payload):
    """Explain every detected track, including tracks without a comparison.

    The leading channel is a summary. It need not be the only channel that
    was measured. Distinguish intentional omission from a failed extraction,
    a weak detection, a gap in coverage and an inconclusive comparison.
    """
    result = {}
    channels = payload['channels']
    for kind in ('audio', 'video', 'both'):
        ch = channels.get(kind)
        if not ch and kind not in media['streams']:
            continue
        trace = readings.get(kind)
        if kind != 'both' and mode not in ('auto', kind):
            label, detail = 'Excluded', 'Your signal setting skipped this track. Choose Auto to check both.'
        elif kind in skipped:
            label, detail = 'No measurement', skipped[kind]
        elif ch:
            if not ch['passed']:
                reasons = ch['reasons']
                if verdict.WEAK in reasons:
                    label = 'Weak signal'
                    detail = ('Try a quieter stretch with a continuous electrical hum.' if kind=='audio'
                              else 'Try a steady view under electric lights.' if kind=='video'
                              else 'Neither track supplies enough consistent signal.')
                elif verdict.FLAT in reasons:
                    label, detail = 'Little variation', verdict.FLAT
                elif verdict.SHORT in reasons or verdict.REPEATS in reasons:
                    label, detail = 'Too short', 'Use a longer continuous section with the original timing.'
                elif verdict.FEW in reasons:
                    label, detail = 'Limited coverage', 'Try a wider date range on the same grid.'
                elif verdict.FIT in reasons or verdict.UNSTABLE in reasons:
                    label = 'Poor fit' if verdict.FIT in reasons else 'Unstable timing'
                    detail = verdict.FIT if verdict.FIT in reasons else verdict.UNSTABLE
                elif reasons == [verdict.OTHER]:
                    label, detail = 'Ambiguous', 'Several intervals fit this pattern too closely to choose one.'
                else:
                    label, detail = 'Inconclusive', reasons[0] if reasons else ''
            elif payload['decision']['verdict'] != 'candidate':
                label, detail = 'Conflict', 'This comparison conflicts with another check.'
            elif ch['corroborated']:
                label, detail = 'Supported jointly', 'This time needed support from both tracks.'
            else:
                label, detail = 'Passed', ''
        elif trace is not None and trace.quality < verdict.SEARCH_QUALITY:
            label = 'Too weak to search'
            if kind == 'audio' and trace.info.get('db', 99) < verdict.MIC_DB:
                detail = (f'The hum stands out by {trace.info["db"]:.2f} dB. '
                          f'A reading requires at least {verdict.MIC_DB:g} dB of contrast.')
            elif kind == 'audio' and trace.info.get('coherence', 1) < verdict.MIC_COHERENCE:
                detail = 'The tone changes too erratically to track the grid.'
            elif kind == 'audio':
                detail = 'The hum carries too little consistent timing information.'
            else:
                detail = 'The frames show too little consistent flicker from electric lighting.'
        else:
            label, detail = 'No comparison', 'No continuous reference interval fit this track and date range.'
        result[kind] = dict(label=label, detail=detail)
    return result


def analyze(path=None, options=None, root=DEFAULT, companion=None, demo=None,
            cancel=None, progress=None, exhaustive=False, decoded=None):
    """Decode and query locally. Neither path nor creation tags enter the result."""
    start = monotonic()
    options = parse_options(options or {})
    mode = options['mode']
    hz = nominal(options['grid'])
    offset, seconds = options['offset'], options['seconds']
    skipped, media, timing = {}, {}, {}
    x = frames = None

    def update(share, message):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if progress:
            progress(float(share), message)

    update(.015, 'Reading the recording')
    if demo == 'room':
        if mode not in ('auto', 'video') or offset or options['grid'] not in ('eu', 'de'):
            raise ValueError('The room sample uses video from the continental grid.')
        with np.load(BASE/'examples/room.npz', allow_pickle=False) as data:
            t, a = data['t'], data['a']
        idx = t < seconds
        frames = (a[idx].repeat(4, axis=1).repeat(4, axis=2), t[idx])
        media.update(duration=120., streams=['video'], demo='room')
    else:
        if demo in ('pub', 'film', 'tone'):
            filename = {'pub': 'pub.wav', 'film': 'vigo.mp4', 'tone': 'tone.wav'}[demo]
            path = BASE/'examples'/filename
            media['demo'] = demo
        if path is None:
            raise ValueError('Choose a recording to analyze.')
        streams, duration = describe(path, cancel)
        audio_path = path
        if companion:
            if mode != 'auto' or 'video' not in streams:
                raise ValueError('Use automatic mode with video first and matching audio second.')
            other, _ = describe(companion, cancel)
            if 'audio' not in other:
                raise ValueError('The companion file contains no audio stream.')
            streams['audio'] = other['audio']
            audio_path = companion
            media['companion'] = True
        if mode != 'auto' and mode not in streams:
            raise ValueError(f'This recording has no {mode} stream.')
        media.update(duration=rounded(duration, 3) if duration else None, streams=list(streams))
        if mode != 'video' and 'audio' in streams:
            update(.04, 'Decoding sound')
            try:
                x = decode(audio_path, streams['audio'], offset, seconds, cancel)
            except ValueError as exc:
                if mode == 'audio' or 'video' not in streams:
                    raise
                skipped['audio'] = str(exc)
        if mode != 'audio' and 'video' in streams:
            update(.08, 'Reading light across frames')
            try:
                target = max(1., min(seconds, duration-offset)) if duration else seconds

                def tick(t):
                    update(.08+.27*min(1., t/target), f'Reading light · {int(t)} s')

                frames = decode(path, streams['video'], offset, seconds, cancel, tick)
            except ValueError as exc:
                if x is None:
                    raise
                skipped['video'] = str(exc)
    if decoded is not None:
        decoded()
    if x is not None:
        media['audio_seconds'] = rounded(len(x)/FS, 3)
    if frames is not None:
        t = frames[1]
        media['video_seconds'] = rounded(t[-1]+np.median(np.diff(t)), 3)
        media['frame_count'] = len(t)
    timing['decode'] = rounded(monotonic()-start, 3)
    ts = monotonic()

    def extracting(kind):
        if kind == 'audio':
            update(.36, 'Tracking the electrical hum')
        else:
            update(.40, 'Separating flicker from movement')

    readings, missed = measure(x, frames, hz, mode, cancel, extracting)
    del x, frames
    skipped.update(missed)
    timing['measure'] = rounded(monotonic()-ts, 3)
    ts = monotonic()

    def searching(key, f):
        update(.44+.54*f, 'Searching '+GRIDS[key])

    payload = compare(readings, options, root, cancel, searching, exhaustive)
    timing['search'] = rounded(monotonic()-ts, 3)
    timing['total'] = rounded(monotonic()-start, 3)
    if not readings and skipped:
        payload['decision']['reasons'] = list(dict.fromkeys(skipped.values()))
    payload['track_status'] = track_status(media, mode, readings, skipped, payload)
    update(1., 'Analysis complete')
    return dict(version=VERSION, options=options, nominal_hz=hz, media=media,
                diagnostics={k: t.summary() for k, t in readings.items()},
                skipped=skipped, seconds_spent=timing, caveat=CAVEAT, **payload)
