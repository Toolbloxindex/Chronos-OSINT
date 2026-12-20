"""Chronos | Local timestamp candidate search for research. No network calls."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from archive import chunks, DEFAULT
from features import FS, decode, estimates, probe, standard
from match import search
from checks import assess, decide


def analyze(signals,diagnostics,grid,folder,cache=None,offset=0,progress=False):
    if not signals:
        return {'decision':{'verdict':'insufficient','reasons':['No usable variation']},'signals':{}}
    # Avoid redundant full-archive searches for identical queries.
    selected = {}
    aliases = {}
    for key in ('audio','video','auto'):
        if key not in signals:
            continue
        copy = next((k for k,v in selected.items() if np.array_equal(v,signals[key])),None)
        if copy is not None:
            aliases[key] = copy
        else:
            selected[key]=signals[key]
    scanned = search(selected,chunks(grid,folder,cache),progress=progress)
    for k,target in aliases.items():
        scanned[k]=scanned[target]
    out={}
    for key,(ranked,count) in scanned.items():
        q = signals[key]
        res = assess(q,ranked,diagnostics,key,offset)
        out[key]=dict(res,eligible_starts=count)
        if ranked:
            out[key]['query_z']=standard(q).round(5).tolist()
            out[key]['reference_z']=standard(ranked[0][2]).round(5).tolist()
    decision = decide(out,diagnostics)
    for key in ('query_z','reference_z'):
        decision.pop(key,None)
    return dict(decision=decision,signals=out)


def measure(path, seconds, offset, grid, mode):
    info=probe(path)
    kinds={s['codec_type'] for s in info['streams']}
    x=m=fps=None
    if mode!='video' and 'audio' in kinds:
        x,_=decode(path,'audio',offset,seconds)
    if mode!='audio' and 'video' in kinds:
        m,fps=decode(path,'video',offset,seconds)
    if m is None and x is None:
        raise ValueError('The selected stream is missing')
    return estimates(x,m,fps,60 if grid=='kr' else 50)


def legacy_main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('media',type=Path)
    p.add_argument('--grid',choices=['kr','gb','de','nordic'],required=True,
                   help='Known grid. kr is the Korean five-day sample, gb Britain, de continental Europe, nordic Nordic grid.')
    p.add_argument('--mode',choices=['auto','audio','video'],default='auto')
    p.add_argument('--data',type=Path,default=DEFAULT,help='Folder with local reference data')
    p.add_argument('--seconds',type=int,default=120,help='Length of excerpt in seconds, up to 900')
    p.add_argument('--offset',type=int,default=0,help='Skip this many seconds. Estimates refer to file start.')
    p.add_argument('--output',type=Path,required=True,help='New local JSON result file')
    p.add_argument('--cache',type=Path,help='Optional directory for trusted Korean logger caches')
    args=p.parse_args()
    if args.output.exists():
        p.error('Choose an unused output filename')
    if args.offset<0 or not 15<=args.seconds<=900:
        p.error('Choose a nonnegative offset and 15 to 900 seconds')
    signals,diagnostics = measure(args.media,args.seconds,args.offset,args.grid,args.mode)
    payload=analyze(signals,diagnostics,args.grid,args.data,args.cache,args.offset,True)
    result = dict(recording=args.media.name,grid=args.grid,
                  clock='Korean dataset local time' if args.grid=='kr' else 'archive UTC',
                  caveat='Experimental. A ranked candidate is not an authenticated time. Always check grid coverage.',
                  offset=args.offset,requested_seconds=args.seconds,
                  actual_seconds=len(signals['auto'])+6 if signals else 0,
                  diagnostics=diagnostics,**payload)
    with args.output.open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
    print(result['decision']['verdict'].upper())
    if result['decision']['verdict']=='candidate':
        print('Investigate',result['decision']['candidate_start'],result['clock'])
    else:
        print(', '.join(result['decision']['reasons']))
    print('Local results saved to',args.output)


def main():
    """Run the same signal-only decision as the local website."""
    import instrument

    if sys.argv[1:2] == ['--legacy']:
        del sys.argv[1]
        return legacy_main()
    p = argparse.ArgumentParser(description=__doc__,
        epilog='Use --legacy as the first argument to reproduce the original prototype.')
    p.add_argument('media', type=Path, nargs='?', help='A local recording')
    p.add_argument('--example', choices=['film', 'pub', 'room', 'tone'],
                   help='Silent research video, pub recording, research light measurements or calibration tone')
    p.add_argument('--companion', type=Path, help='Separate audio beginning at the same instant as the video')
    p.add_argument('--grid', choices=[*instrument.GROUPS, *instrument.GRIDS], default='eu',
                   help='Default eu searches four European grids. na covers four North American grids '
                        'in March–May 2026. kr covers five study days in September 2021.')
    p.add_argument('--mode', choices=['auto', 'video', 'audio'], default='auto')
    p.add_argument('--data', type=Path, help='Reference folder or Chronos.grid')
    p.add_argument('--seconds', default=180, type=int, help='Read up to this many seconds, from 8 to 900')
    p.add_argument('--offset', default=0, type=int, help='Skip this many seconds before analysis')
    p.add_argument('--from', dest='begin', default='', help='First day to search, YYYY-MM-DD in UTC')
    p.add_argument('--to', dest='end', default='', help='Last day to search, YYYY-MM-DD in UTC')
    p.add_argument('--output', type=Path, help='Save diagnostics including possible rejected times to new JSON')
    p.add_argument('--json', action='store_true', help='Print diagnostics as JSON')
    p.add_argument('--progress', action='store_true', help='Show progress on stderr')
    args = p.parse_args()
    if bool(args.media) == bool(args.example) or (args.example and args.companion):
        p.error('Choose one media file or a built-in example.')
    if args.output and args.output.exists():
        p.error('Choose a new JSON filename.')
    if args.data is None:
        from launch import local_volume
        args.data = local_volume() or DEFAULT
    if args.data != DEFAULT and not args.data.exists():
        p.error('The reference path does not exist.')
    options = dict(mode=args.mode, grid=args.grid, offset=args.offset, seconds=args.seconds)
    options.update({'from': args.begin, 'to': args.end})
    last = -1

    def update(f, label):
        nonlocal last
        percent = int(f*100)
        if percent != last:
            print(f'{percent:3}%  {label}', file=sys.stderr, flush=True)
            last = percent

    result = instrument.analyze(args.media, options, args.data, args.companion, args.example,
                                progress=update if args.progress else None)
    data = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x', encoding='utf-8') as out:
            print(data, file=out)
    if args.json:
        print(data)
        return
    decision = result['decision']
    if decision['verdict'] == 'candidate':
        print('Estimated file start', decision['candidate_start_utc'])
        if decision.get('clock_note'):
            print(decision['clock_note'])
        print('Grid', instrument.GRIDS[decision['grid']], '· Signal', decision['leading_channel'])
    else:
        print('Insufficient evidence')
        print(' '.join(decision['reasons']))
    print(result['caveat'])
    print('Processing time', result['seconds_spent']['total'], 'seconds')


if __name__=='__main__':
    try:
        main()
    except (ValueError,OSError) as exc:
        sys.exit(str(exc))
