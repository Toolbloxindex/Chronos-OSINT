"""Conservative open-set decision rule. No calendar labels enter these checks.

A high correlation alone is common in large archives, particularly when
only a few slow changes are visible. Require detection, absolute fit,
distinctiveness and temporal support before surfacing a time.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

import interarea
import motion_match
from retrieve import combined
from traces import Trace, corr, rounded

WEAK = 'There is too little consistent electrical signal in this excerpt.'
ONE_LINE = 'A second supporting tone is missing. In a short recording, a motor can mimic electrical hum.'
FLAT = 'The frequency changes too little to identify a recording time.'
REPEATS = 'This short pattern can repeat at other times. Try a longer continuous excerpt.'
SHORT = 'This excerpt is too short to separate similar grid patterns.'
OTHER = 'Another part of the archive fits almost as well.'
FIT = 'The closest reference does not follow the measured changes closely enough.'
FEW = 'Too few distinct reference times are available for comparison.'
CONFLICT = 'The sound and light point to different recording times.'
CADENCE_CONFLICT = 'Records sampled at different rates support different times.'
AREA_CONFLICT = 'The local and distant grid comparisons support different recording times.'
MOTION_CONFLICT = 'The two moving-camera comparisons support different recording times.'
MULTISCALE = 'The match does not hold up across different time scales.'
MISSING = 'No continuous reference interval covers this search.'
UNSTABLE = 'The camera or recorder clock appears unstable.'
SEARCH_QUALITY = .23
MIC_DB = 1.5
MIC_COHERENCE = .024


def agreement(a, v):
    start = max(a.start, v.start)
    end = min(a.start+a.seconds, v.start+v.seconds)
    if end-start < 8:
        return None
    def crop(q):
        return q.y[(start-q.start)*10:(end-q.start)*10]
    x, y = crop(a), crop(v)
    # Compare channels at the coarser of the two measurement bandwidths.
    if v.relative:
        y = ndi.gaussian_filter1d(y, 15, mode='nearest')
    if a.sigma < 1:
        x = ndi.gaussian_filter1d(x, 13, mode='nearest')
    if v.sigma < 1 and not v.relative:
        y = ndi.gaussian_filter1d(y, 15, mode='nearest')
    cc = corr(x[10:-10], y[10:-10])
    delta = abs(float(np.median(x-y)))
    return start, end, x, y, cc, delta


def queries(measured):
    """Add an aligned query only when both streams tell a consistent story."""
    out = dict(measured)
    a, v = out.get('audio'), out.get('video')
    if a is None or v is None:
        return out, None
    r = agreement(a, v)
    if r is None:
        return out, None
    start, end, x, y, cc, delta = r
    if not v.relative and a.sigma < 1 and v.sigma < 1:
        # Both measurements support subsecond comparison. Keep their two
        # full-band searches and the conflict check. A third, blurred copy
        # discards the timing detail and cannot independently pass a time.
        return out, cc
    if (cc >= .58 and delta <= 14 and not v.relative and
            min(a.quality, v.quality) >= .31 and end-start >= 16):
        w = np.clip(a.quality**2/(a.quality**2+v.quality**2), .2, .8)
        f = w*x+(1-w)*y
        info = dict(method='Aligned sound and light', audio_weight=rounded(w, 3),
                    coherence=rounded(cc, 4), line_hz=v.info['line_hz'])
        out['both'] = Trace('both', f, info, np.ones(end-start),
                            float(.5*(a.quality+v.quality)), start=start)
    return out, cc


def carrier_supported(match):
    """Two regional phase fits and the original search select one interval.

    The models use related data. Require a clear, stable carrier, support
    from the broader spectrum, and both slopes and levels to match. The
    regional score is already penalized for the number of eligible starts.
    """
    s = match['stats']
    p = match['plan']
    info = p.trace.info
    return bool(match['grid']=='de' and p.rate==1 and p.trace.kind=='audio'
                and s.get('carrier_support',0.)>=7. and s.get('carrier_gap',0.)>=4.
                and s.get('carrier_deficit',99.)<=.01 and s.get('carrier_noise',99.)<=4.
                and abs(s.get('clock_bias_mhz',99.))<=4. and abs(s['bias'])<=5.
                and abs(s.get('phase_shift_s',99.))<1.4
                and s.get('phase_deficit',99.)<=.5 and s.get('overtone_deficit',99.)<=.5
                and s.get('overtone_margin',0.)>=15. and s.get('phase_margin',0.)>=.20
                and s.get('frequency_margin',-99.)>=-np.log(1.5)
                and s['correlation']>=.97 and s['changes']>=.75 and min(s['halves'])>=.90
                and .80<=s['gain']<=1.2 and s['fit']<=1.5 and s['variation']>=2.
                and info.get('db',0.)>=5. and info.get('coherence',0.)>=.25)


def wide_supported(match):
    """Support under different inter-station covariances, at one time."""
    s = match['stats']
    if s.get('wide_support',0.) < 7.:
        return False
    p = match['plan']
    t = p.trace
    return bool(match['grid']=='de' and p.rate==1 and t.kind=='audio'
                and 60<=t.seconds<=180 and t.info.get('supported_harmonics',0)>=4
                and s['wide_gap']>=5. and s['wide_deficit']<=.01 and s['wide_noise']<=4.
                and s['wide_phase']>=max(15.,.35*t.seconds)
                and s['wide_panel']>=max(30.,.5*t.seconds)
                and s['initial_gap']>=.40 and s['initial_tail']>=.65
                and s['phase_margin']>.04 and s['frequency_margin']>=.40
                and abs(s['clock_bias_mhz'])<=3. and abs(s['phase_shift_s'])<1.2
                and s['correlation']>=.97 and s['changes']>=.65 and min(s['halves'])>=.90
                and .80<=s['gain']<=1.2 and abs(s['bias'])<=4. and s['fit']<=2.
                and s['variation']>=2. and s['distinct']>=20
                and t.info.get('db',0.)>=5. and t.info.get('coherence',0.)>=.20)


def multiline_supported(match):
    """Require the same initial and final interval and several strong lines.

    On both rankings, require at least log(2) separation from the nearest
    distinct rival and log(3) from the distribution of other peaks. The
    raw search uses squared error. The reranked score includes phase.
    """
    p, s = match['plan'], match['stats']
    if ('initial_gap' not in s or p.rate!=1 or p.trace.kind!='audio'
            or not 60<=p.trace.seconds<=120 or p.trace.relative
            or p.trace.info.get('line_hz',1)!=50*p.trace.info.get('harmonic',0)
            or s['distinct']<20):
        return False
    if (s['strong_orders']<3 or s['carrier_energy']<200. or s['secondary_energy']<75.
            or s['initial_gap']<np.log(2.) or s['initial_tail']<np.log(3.)
            or s['frequency_margin']<np.log(2.) or s['phase_margin']<.15
            or s['phase_deficit']>.5 or s['overtone_deficit']>.5
            or s.get('phase_loss',np.inf)>.8*p.trace.seconds
            or abs(s['clock_bias_mhz'])>4. or abs(s['phase_shift_s'])>1.3):
        return False
    # With a modest gain from the overtone panel, require additional
    # support from both regional models after the archive size penalty.
    if s['overtone_margin'] < .5*p.trace.seconds and not (
            match['grid']=='de' and s['overtone_margin']>=5.
            and s.get('carrier_support',0.)>0. and s.get('carrier_gap',0.)>=5.
            and s.get('carrier_deficit',99.)<=.01):
        return False
    return bool(s['correlation']>=.96 and s['changes']>=.85 and min(s['halves'])>=.90
                and abs(s['bias'])<=5. and s['variation']>=2.5 and s['fit']<=1.5
                and .80<=s['gain']<=1.2 and p.trace.info.get('db',0.)>=4.5
                and p.trace.info.get('coherence',0.)>=.15)


def rapid_supported(match):
    """A distinct half-second sequence is present at both bandwidths."""
    p,s = match['plan'],match['stats']
    if s.get('rapid_margin',0.)<1.30:
        return False
    return bool(p.trace.kind=='audio' and 10<=p.trace.seconds<=24
                and p.rate==1 and p.sigma<1 and s['alignment_step_s']==.5
                and getattr(p.trace,'rapid',None) is not None
                and s['detail_budget']>2.3 and s['rapid_shift_delta']<.08
                and min(s['detail_gain'],s['rapid_gain'])>=.47
                and s['detail_fit']>=4. and s['rapid_fit']>=2.7
                and abs(s['bias'])<5. and s['changes']>.84 and s['correlation']>.96
                and s['separation']>=1.35 and s['tail_gap']>=1.95 and s['distinct']>=20)


def carrier_gaps(plan):
    """Stronger smoothing leaves fewer independent changes in a short clip.

    Compare usable duration in units of the narrowest carrier filter.
    The .56 s path drops one second at either end. The .85 s path
    has a smaller bandwidth and has to drop two seconds at either end.
    """
    n = plan.trace.seconds
    effective = n
    if plan.rate == 1 and .56 < plan.trace.sigma < 1:
        effective = 2+max(0,n-2*plan.trim)*.56/plan.trace.sigma
    return ((1.85, 2.5) if effective < 14 else (1.35, 1.95) if effective < 30
            else (1.05, 1.50) if effective < 40 else (.85, 1.25))


def checks(match):
    p, s = match['plan'], match['stats']
    stream = p.trace
    n = stream.seconds
    quality = stream.quality
    info = stream.info
    gap, tail = s['separation'], s['tail_gap']
    reasons = []
    threshold = .8
    if s['distinct'] < 10 or match['count'] < 900:
        reasons.append(FEW)
    rapid = rapid_supported(match)
    if s.get('shape_budget', 1.) <= 0. and not rapid:
        reasons.append(REPEATS)
    if quality < .30:
        reasons.append(WEAK)
    if abs(s['bias']) > (38 if stream.relative else 18):
        reasons.append(UNSTABLE)
    if 'rotation_gap' in s:
        # At a transition between lamps, local frequency estimates can
        # stray even while changes and direct rotations remain consistent.
        # Permit a greater level error only with strong direct phase
        # support in a long recording and agreement on the faster changes.
        if (stream.kind!='video' or p.rate!=1 or not info.get('moving')
                or stream.rotations is None or n<90 or s['distinct']<20
                or info.get('scan_support',0.)<=.55 or info.get('phase_lock',0.)<.20
                or abs(info.get('spatial_bin',0.))<.125 or info.get('db',0.)<10.
                or info.get('coherence',0.)<.30 or info.get('uncertainty_mhz',99.)>7.5):
            reasons.append(WEAK)
        if (s['variation']<2. or s['max_bias']>8. or s['changes']<.84
                or min(s['slope_halves'])<.7 or min(s['halves'])<.75):
            reasons.append(FIT)
        # A good velocity fit can come from an unrelated smooth ramp.
        # Direct phase must prefer this time too. Allow a small phase
        # disagreement only when the original level search independently
        # picked this interval and passed every test except a narrow gap.
        phase_floor = .15 if n<150 else 0.
        if s.get('level_support',0.)>=.9:
            phase_floor = -.20
        velocity = (s['lowest_correlation']>=.95 and s['lowest_changes']>=.75
                    and s['fit']<=(2.5 if n<150 else 5.) and s['rotation_gap']>=phase_floor
                    and s['velocity_gap']>=.08 and s['robust_gap']>0.)
        angular = (n>=150 and s['lowest_correlation']>=.85 and s['lowest_changes']>=.80
                   and s['fit']<=12. and s['rotation_gap']>=.20 and s['velocity_gap']>0.
                   and min(s['slope_halves'])>=.75 and s['separation']>=.50
                   and s['tail_gap']>=.85)
        if not (velocity or angular):
            reasons.append(MULTISCALE)
        if gap<.26 or tail<.50:
            reasons.append(OTHER)
        return list(dict.fromkeys(reasons)),.26,.50
    if 'area_support' in s:
        # A distant station may have a different oscillation pattern.
        # The two scales use the same observations. Demand both, and
        # discount the full search size, including the other regions.
        visual = stream.kind=='video'
        minimum = 8. if visual else 6.
        if (match['grid']!='nordic' or not interarea.eligible(p)
                or s['area_support']<minimum or s['area_fixed']<minimum-1.
                or s['area_fixed_gap']<4. or s['area_residual']>1.5
                or s['area_rank']>100 or s['distinct']<20):
            reasons.append(MULTISCALE)
        if (s['correlation']<.96 or s['changes']<.70 or min(s['halves'])<.75
                or s['fit']>1.3 or abs(s['bias'])>8. or s['variation']<1.5):
            reasons.append(FIT)
        if (info.get('db',0.)<16. or info.get('coherence',0.)<(.68 if visual else .80)):
            reasons.append(WEAK)
        if gap<6. or tail<10.:
            reasons.append(OTHER)
        return list(dict.fromkeys(reasons)),6.,10.

    if stream.relative:
        # Near-synchronous light. The short high-rate study clips require
        # particularly good shape, margin, and an identifiable spatial mode.
        high = p.rate > 1
        if n < 10:
            reasons.append(SHORT)
        if s['variation'] < 1.0:
            reasons.append(FLAT)
        if (info.get('spatial_fraction', 0) < .75 or info.get('coherence', 0) < .32
                or info.get('amplitude', 0) < .05):
            reasons.append(WEAK)
        if high:
            threshold, spread = ((.80, 1.15) if n < 12 else (.70, 1.) if n < 15
                                 else (.60, .90) if n < 25 else (.55, .85))
            # At nearly synchronous frame rates the absolute optical gain
            # is uncertain. An unrelated ramp can follow almost perfectly
            # if both gain and level are arbitrary. Check the original
            # level too, even when sound prefers the same time.
            if (s['top'] < .90 or s['changes'] < (.80 if n < 20 else .67)
                    or s['correlation'] < .98 or abs(s['bias']) > 4.
                    or not .50 < s['gain'] < 1.65):
                reasons.append(FIT)
            if n < 30 and (s['correlation']**2 < .99 or s['top'] < .95):
                # With unknown optical gain, less than half a minute can
                # look almost identical at two different times. Unless
                # the fit explains 99% of the level variance and preserves
                # the faster changes, demand a fourfold score advantage.
                if gap < np.log(4.) or tail < np.log(6.):
                    reasons.append(MULTISCALE)
        else:
            threshold, spread = (.85, 1.22) if n < 60 else (.57, .93)
            if n < 25:
                reasons.append(SHORT)
            if s['top'] < .84 or s['correlation'] < .86 or s['changes'] < .50:
                reasons.append(FIT)
    elif stream.kind == 'audio':
        precise = p.sigma < 1.1
        if info.get('db', -1) < MIC_DB or info.get('coherence', 0) < MIC_COHERENCE:
            reasons.append(WEAK)
        if s['variation'] < (.72 if precise else 1.75):
            reasons.append(FLAT)
        if precise:
            threshold, spread = carrier_gaps(p)
            if rapid and n < 14:
                threshold, spread = 1.35, 1.95
            if n < 10:
                reasons.append(SHORT)
            # A large ramp can hide a poor fit to the faster fluctuations
            # even at correlation > .99. For short, clean carriers demand
            # sub-millihertz residuals after removing the slow drift.
            if n <= 60 and s.get('carrier_residual_mhz',0.) > .30+.01*n:
                reasons.append(MULTISCALE)
            # A complete one-second record still rounds the reference to
            # whole mHz. If disagreement is larger than rounding noise,
            # a short match must be especially distinct. Never treat an
            # interpolated half second as a measured sample.
            if n < 30 and s.get('alignment_step_s', 1.) >= 1. and s['fit'] > .35:
                threshold, spread = max(threshold, 1.85), max(spread, 2.55)
            if (s['correlation'] < .94 or s['changes'] < .72 or s['fit'] > (1.1 if n < 30 else 3.5)
                    or abs(s['bias']) > 10):
                reasons.append(FIT)
        else:
            threshold, spread = (1.30, 1.78) if n < 80 else (1.18, 1.7)
            wide_mic = wide_supported(match)
            regional_mic = carrier_supported(match)
            if n < 30:
                reasons.append(SHORT)
            if (n<60 and info.get('line_hz',1)==50*info.get('harmonic',0)
                    and info.get('supported_harmonics',0)<2):
                reasons.append(ONE_LINE)
            if (abs(s.get('phase_shift_s', 0)) >= 1.59 and
                    abs(s.get('phase_loss', 0)) > 2*n):
                reasons.append(UNSTABLE)
            if n < 80 and s.get('frequency_margin', 1.) < .18 and not regional_mic:
                # Direct carrier fitting can lock onto a harmonic at the
                # wrong time. On a short excerpt it must also beat its
                # runner-up on the measured frequency changes alone by
                # about 20 percent in the ratio of squared errors.
                reasons.append(MULTISCALE)
            # Use a smaller gap only if the directly measured carriers
            # independently favor the same interval over its rival, the
            # clock correction is small, and a clear line was detected.
            if (s.get('phase_weight', 0) > .43 and s.get('phase_margin', 0) > .12
                    and abs(s.get('clock_bias_mhz', 99)) < (4. if n<105 else 8.) and s['changes'] > .48
                    and info.get('db', 0) >= 7 and info.get('coherence', 0) > .22):
                threshold, spread = ((.95, 1.5) if n < 45 else (.81, 1.26) if n < 80
                                     else (.78, 1.16))
            if info.get('coherence', 0) > .70 and info.get('db', 0) > 10 and n >= 105:
                threshold, spread = .77, 1.03
            if n < 105:
                # When a day is missing, two unrelated ramps can look
                # convincing in both a smoothed trace and a few carriers.
                # Allow a smaller gap only with substantial support from
                # the wider harmonic panel at the fitted clock offset.
                # Large phase losses or recorder corrections can make
                # unrelated oscillations fit a restricted search. Keep
                # the ordinary gap tests then, even on a strong panel.
                wide = (abs(s.get('clock_bias_mhz',99.))<=4.
                        and s.get('phase_loss',np.inf)<=.8*n
                        and s.get('overtone_margin', 0) >= max(24., n*.5)
                        and s.get('overtone_deficit', 10) < .5
                        and s.get('frequency_margin', 0) > .3)
                min_gap, min_tail = ((.85, 1.30) if wide else (1.10, 1.55)
                                     if n < 80 else (1., 1.40))
                threshold = max(threshold, min_gap)
                spread = max(spread, min_tail)
            if multiline_supported(match):
                threshold, spread = np.log(2.), np.log(3.)
            elif regional_mic:
                # The two meter fits have their own distinct-time margins.
                # Retain minimum separation on the original ranking too.
                threshold, spread = .5, 1.2
            elif wide_mic:
                threshold, spread = .65, .95
            if n < 105 and (info.get('coherence', 0.) < .1 or info.get('db', 0.) < 4.):
                # Faint hum can follow the same broad ramp as the lamp at
                # an unrelated time. Require fivefold error separation
                # from the nearest rival and tenfold from the wider field.
                threshold = max(threshold, np.log(5.))
                spread = max(spread, np.log(10.))
            if (s['correlation'] < .82 or s['changes'] < .35 or s['fit'] > 11
                    or min(s['halves']) < .30):
                reasons.append(FIT)
    elif stream.kind == 'video' and p.sigma < 1:
        if info.get('db', 0) < 16 or info.get('coherence', 0) < .68:
            reasons.append(WEAK)
        if s['variation'] < 1.1:
            reasons.append(FLAT)
        if n < 12:
            reasons.append(SHORT)
        threshold, spread = ((1.85, 2.55) if n < 15 else (1.42, 2.1) if n < 23
                             else (1.09, 1.58) if n < 40 else (.86, 1.28))
        if p.rate > 1:
            # A high-rate record compares two precise local measurements.
            # Even an excellent correlation can hide a different ramp.
            # Bound error by half a millihertz. With a particularly quiet
            # light track use a tighter envelope from its phase residual
            # in mHz s over a half-second, plus an alignment allowance.
            budget = min(.50, .15+2.*info.get('phase_noise',1.))
            if (s['fit'] > budget or s['changes'] < .80 or abs(s['bias']) > 5.
                    or s['correlation'] < .97):
                reasons.append(FIT)
            threshold, spread = max(threshold, 1.25), max(spread, 1.75)
        if (s['correlation'] < .94 or s['changes'] < .67 or s['fit'] > (1.2 if n < 30 else 3.)
                or abs(s['bias']) > 10):
            reasons.append(FIT)
    else:
        if stream.kind == 'video':
            if info.get('db', 0) < 7 or info.get('coherence', 0) < .18:
                reasons.append(WEAK)
            if n < 40 and stream.optical is None:
                # With only the slow trajectory a short load ramp can
                # produce a strong accidental match. Require the detailed
                # illumination measurement for a short absolute reading.
                reasons.append(SHORT)
        if s['variation'] < 1.5:
            reasons.append(FLAT)
        if n < 18:
            reasons.append(SHORT)
        threshold, spread = ((1.25, 1.7) if n < 40 else (.72, 1.02) if n < 80 else (.59, .93))
        if (s['correlation'] < .86 or s['changes'] < .45 or s['fit'] > 9
                or min(s['halves']) < .35):
            reasons.append(FIT)
        if info.get('moving'):
            # Require visible rolling-shutter structure. A frame-wide
            # change alone can follow the same smooth path as the grid.
            if (abs(info.get('spatial_bin', 0.)) < .125
                    or info.get('scan_support', 0.) <= .5):
                reasons.append(WEAK)
            # A smoothly varying exposure or an unrelated lamp can also
            # follow a plausible trajectory. Require strong support in
            # both halves and agreement in the changes as well as levels.
            # Short walks have few independent changes after smoothing.
            # Ask for about 80% of the change variance on short walks.
            # Keep the phase lag trace at 64% for every duration.
            # A long smooth ramp can align with another grid while the
            # directly measured phase changes disagree.
            short_walk = n <= 120
            if (s['correlation'] < .96 or s['changes'] < (.90 if short_walk else .80)
                    or s['fit'] > (2.5 if short_walk else 4.)
                    or min(s['halves']) < .75 or abs(s['bias']) > 8.
                    or info.get('uncertainty_mhz', 99.) > 7.5):
                reasons.append(FIT)
            if n < 80:
                threshold, spread = max(threshold, 1.), max(spread, 1.45)
            # Recheck the raw phase rotations separately. They must support
            # this time in level and slope, with no distinct interval
            # reducing their weighted error by a factor of two or more.
            if (info.get('phase_lock', 0.) < (.35 if n < 90 else .30)
                    or s.get('fluctuations', 0.) < (.65 if short_walk else .5)
                    or s.get('fluctuation_error', 99.) > (1.55 if short_walk else 2.2)
                    or s.get('lag_correlation', 0.) < .94
                    or s.get('lag_changes', 0.) < .80
                    or s.get('lag_fit', 99.) > 5.
                    or s.get('lag_penalty', 99.) >= np.log(2.)):
                reasons.append(MULTISCALE)
        if 'regional_support' in s:
            # A correction for geography can improve rank, but a large
            # margin from that model alone is not sufficient. A short
            # list selected from years of data produces strong chance fits.
            local = (s['detail_support'] > .15 and s['detail_margin'] >= max(.85, threshold))
            floor = max(17., np.log(max(1, match['count']))+7.)
            # Only continental Europe has a geographically separated
            # calibration. This check is a veto, never an independent vote.
            regional = (match['grid'] == 'de' and n >= 60 and s['slow_margin'] >= threshold
                        and s['slow_support'] > -.25
                        and s['regional_support'] >= floor and s['regional_margin'] > 1.
                        and s['detail_margin'] > -.40 and abs(s['bias']) < 10)
            if not local and not regional:
                reasons.append(MULTISCALE)
    if p.rate < 1:
        # A separate, more demanding test for a 4 s reference. Its score
        # is never directly compared with a 1 s reference score.
        threshold, spread = max(threshold, 1.18), max(spread, 1.65)
        if (s['correlation'] < .92 or s['changes'] < .56 or min(s['halves']) < .5
                or not stream.relative and (s['fit'] > 6 or abs(s['bias']) > 12)):
            reasons.append(FIT)
    if gap < threshold or tail < spread:
        reasons.append(OTHER)
    return list(dict.fromkeys(reasons)), threshold, spread


def same(a, b):
    return a['grid'] == b['grid'] and abs(a['start']-b['start']) <= 5


PAIR_FRACTION = .85


def paired_support(a, v, joint=None):
    """Limited support for a marginal microphone match from an optical search.

    Both sensors see one electrical process. Agreement on a smooth ramp is
    cheap, especially for a short clip. Require agreement on fluctuations,
    a stable high-contrast lamp, a wide panel of microphone harmonics and
    two separate full-archive searches. The blend can only veto a conflict.
    """
    pa, pv = a['plan'], v['plan']
    mic, cam = pa.trace, pv.trace
    sa, sv = a['stats'], v['stats']
    if (pa.rate != 1 or pv.rate != 1 or mic.relative or cam.relative
            or mic.kind != 'audio' or cam.kind != 'video'
            or mic.spectrum is None or cam.optical is None or cam.info.get('moving')
            or a['grid'] != v['grid'] or abs(a['start']-v['start']) > 2
            or a['reasons'] != [OTHER] or set(v['reasons'])-{OTHER, MULTISCALE}
            or joint and (not same(joint, a) or not same(joint, v))):
        return False
    if (min(mic.quality, cam.quality) < .6 or mic.info.get('coherence',0.) < .25
            or mic.info.get('db',0.) < 5 or cam.info.get('coherence',0.) < .8
            or cam.info.get('db',0.) < 16 or len(mic.info.get('harmonics',[])) < 3):
        return False
    for m in (a, v):
        s = m['stats']
        if (s['separation'] < PAIR_FRACTION*m['required']
                or s['tail_gap'] < PAIR_FRACTION*m['required_tail']
                or s['correlation'] < .97 or s['changes'] < .8 or s['fit'] > 1.5
                or min(s['halves']) < .92 or not .8 < s['gain'] < 1.25
                or abs(s['bias']) > 4 or s['variation'] < 2):
            return False
    if (sa.get('frequency_margin',0.) < .5 or sa.get('phase_margin',0.) < .25
            or sa.get('phase_deficit',99.) > .5 or abs(sa.get('clock_bias_mhz',99.)) > 4
            or sa.get('overtone_deficit',99.) > .5
            or sa.get('overtone_margin',0.) < mic.seconds):
        return False
    if MULTISCALE in v['reasons']:
        # A geographically separated meter can disagree at high frequency.
        # Limit the exception to the grid used for the regional model.
        if (v['grid'] != 'de' or sv.get('detail_margin',-1.) < -.2
                or sv.get('slow_margin',0.) < .15 or sv.get('regional_margin',0.) < 3.
                or sv.get('regional_support',0.) < np.log(max(v['count'],1))+10):
            return False
    span = agreement(mic, cam)
    if not span:
        return False
    start, end, x, y, cc, offset = span
    if end-start < 45 or cc < .95 or offset > 3:
        return False
    u, w = [(z-ndi.gaussian_filter1d(z,30))[35:-35:5] for z in (x,y)]
    return bool(corr(u,w) >= .8 and corr(np.diff(u),np.diff(w)) >= .6
                and np.std(u-w) < 1.)


def evaluate(tables, kinds=None):
    """Return one decision plus independent audit results for the streams.

    tables maps grid to a key -> Table mapping. Every input to the decision
    has already been measured and searched, without knowing its label.
    """
    sources = {}
    for channels in tables.values():
        for key, t in channels.items():
            if kinds is None or key in kinds:
                sources[key] = t.plan.trace
    matches = {}
    area_conflict = False
    motion_conflict = False

    def add(key, origin, mic=None):
        nonlocal area_conflict, motion_conflict
        data = {g: rows[origin] for g, rows in tables.items() if origin in rows}
        best = combined(data, mic)
        if best is not None:
            reasons, minimum, spread = checks(best)
            best.update(kind=key, reasons=reasons, accepted=not reasons,
                        required=minimum, required_tail=spread)
            if key=='video' and best['plan'].trace.rotations is not None:
                # This is another fit of the same pixels. It does not
                # count as sound or qualify for a paired gap reduction.
                other = motion_match.compare(data)
                if other is not None:
                    if (best['grid']==other['grid'] and abs(best['start']-other['start'])<=2.
                            and not set(reasons)-{OTHER} and best['stats']['tail_gap']>=spread):
                        other['stats']['level_support'] = float(best['stats']['separation']/minimum)
                    flags,gap,tail = checks(other)
                    if not flags:
                        if best['accepted']:
                            motion_conflict |= not same(best,other)
                        else:
                            other.update(kind=key,reasons=[],accepted=True,
                                         required=gap,required_tail=tail)
                            best = other
            if key in ('audio','video') and 'nordic' in data:
                # The distant-station comparison is another hypothesis
                # for the same signal, never an independent channel.
                other = interarea.compare(data['nordic'],best['count'])
                if other is not None:
                    flags, gap, tail = checks(other)
                    if not flags:
                        if best['accepted']:
                            area_conflict |= not same(best,other)
                        else:
                            other.update(kind=key,reasons=[],accepted=True,
                                         required=gap,required_tail=tail)
                            best = other
            matches[key] = best
    for key in sources:
        add(key, key)
    if {'audio', 'video'} <= sources.keys() and sources['video'].relative:
        if (sources['audio'].quality > .25 and sources['audio'].info.get('db', 0) > 3
                and sources['audio'].info.get('coherence', 0) > .18):
            add('both', 'video', sources['audio'])

    if not matches:
        return dict(accepted=False, reasons=[MISSING], matches=matches, best=None, agreement=False)
    a, v = matches.get('audio'), matches.get('video')
    joint = matches.get('both')
    if joint and v and joint['plan'].trace.relative and joint['accepted']:
        # A microphone test conditioned on the visual short list is not
        # independent confirmation. It can resolve a moderate margin, but
        # cannot rescue ambiguous optical matches by itself.
        vs = v['stats']
        if (not same(joint, v) or vs['separation'] < .5*v['required']
                or vs['tail_gap'] < .5*v['required_tail']):
            joint.update(accepted=False, reasons=[OTHER])
    if joint and not joint['plan'].trace.relative and joint['accepted']:
        # A smoothed blend can fit many smooth but unrelated grid records.
        # It may sharpen an independently supported time, never introduce one.
        if not any(m and m['accepted'] and same(joint, m) for m in (a, v)):
            joint.update(accepted=False, reasons=[OTHER])
    corroboration = bool(a and v and same(a, v) and
                         min(a['plan'].trace.quality, v['plan'].trace.quality) > .28)
    conflict = bool(a and v and a['accepted'] and v['accepted'] and not same(a, v))
    # Both channels can prefer the *same* wrong interval if it tracks a
    # similar load ramp. They share the underlying signal. Give agreement
    # limited credit only if at least one stream is close to passing alone.
    if (corroboration and not conflict and not v['accepted']
            and paired_support(a, v, joint)):
        a.update(accepted=True, corroborated=True, support_fraction=PAIR_FRACTION, reasons=[])
    if (corroboration and not conflict and a['plan'].rate >= 1
            and v['plan'].rate > 1 and v['plan'].trace.relative
            and a['plan'].trace.info.get('coherence', 0.) > .18
            and a['plan'].trace.info.get('db', 0.) >= 4.
            and v['stats']['separation'] >= .5):
        for m in (a, v):
            s = m['stats']
            if (m['reasons'] == [OTHER] and s['separation'] >= .70*m['required']
                    and s['tail_gap'] >= .70*m['required_tail']):
                m['accepted'] = True
                m['corroborated'] = True
                m['reasons'] = []

    def merit(m):
        s, t = m['stats'], m['plan'].trace
        fit = min(1., max(0., s['correlation']))
        distinct = min(2., s['separation']/m['required'])
        return (int(m['accepted']), .45*distinct+.40*t.quality+.15*fit,
                int(m['kind'] == 'both'))
    best = max(matches.values(), key=merit)
    # A blended signature may not override a conflicting independently
    # supported time. In that case explicitly return insufficient evidence.
    for match in matches.values():
        if match['accepted'] and best['accepted'] and not same(match, best):
            conflict = True
    if area_conflict:
        return dict(accepted=False,reasons=[AREA_CONFLICT],matches=matches,best=best,agreement=False)
    if motion_conflict:
        return dict(accepted=False,reasons=[MOTION_CONFLICT],matches=matches,best=best,agreement=False)
    if conflict:
        return dict(accepted=False, reasons=[CONFLICT], matches=matches, best=best, agreement=False)
    return dict(accepted=best['accepted'], reasons=[] if best['accepted'] else best['reasons'],
                matches=matches, best=best, agreement=corroboration)


def across_rates(tables, sparse=None, kinds=None):
    """Keep 4 s and 1 s decisions separate. Never promote a conflict."""
    main = evaluate(tables, kinds)
    if not sparse:
        return main
    other = evaluate({'de': sparse}, kinds)
    if main['accepted'] and other['accepted'] and not same(main['best'], other['best']):
        return dict(accepted=False, reasons=[CADENCE_CONFLICT], matches=main['matches'],
                    best=main['best'], agreement=False)
    if not main['best'] or other['accepted']:
        return other
    return main
