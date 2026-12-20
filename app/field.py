"""Blind numeric archive lookup. Labels are only used to score and to exclude a month in controls."""
from chronos import *
from datetime import datetime
import csv
LABELS={
 '15979796':('de','2011-07','Paderborn fair','iPhone 4'),
 '76711861':('de','2019-02','Hamburg planetarium · edited','iPhone 8'),
 '190616919':('de','2023-09','Rottleberode station','iPhone 5s'),
 '194993217':('de','2026-06','Pyrkon hall · muted, 480p','iPhone 13'),
 '190787781':('nordic','2026-04','Gulls at a window · muted','iPhone 13'),
 '191311796':('nordic','2026-05','SweArena · match 26','iPhone 13'),
 '191115301':('nordic','2026-05','SweArena · match 19b','iPhone 13'),
 '191307453':('nordic','2026-05','SweArena · match 25','iPhone 13'),
 '191113233':('nordic','2026-05','SweArena · match 13','iPhone 13'),
 'boots':('gb','2021-11','Nottingham library · audio','Galaxy S8')}
def run(grid,inputs=Path('research'),outputs=Path('artifacts')):
    traces,diag={},{}
    for k,(g,*_) in LABELS.items():
        path=inputs/(k+'.npz')
        if g!=grid or not path.exists():continue
        with np.load(path,allow_pickle=False) as a:
            diag[k]=json.loads(str(a['d']))
            for kind in ('video','audio','auto'):
                if kind in a and (kind!='auto' or diag[k]['used']=='both'):
                    traces[(k,kind)]=a[kind]
    if not traces:raise ValueError('No traces')
    print(grid,list(traces),flush=True)
    stats=search(traces,chunks(grid),progress=True)
    for k,d in diag.items():
        result={}
        for mask in [False,True]:
            scores={}
            for (file,kind),(ranked,count) in stats.items():
                if file!=k:continue
                q=traces[(k,kind)]
                valid=[v for v in ranked if not mask or v[3].strftime('%Y-%m')!=LABELS[k][1]]
                r=assess(q,valid,d,kind)
                if valid and not mask:
                    r.update(query_z=standard(q).round(5).tolist(),reference_z=standard(valid[0][2]).round(5).tolist(),eligible_starts=count)
                scores[kind]=r
            if 'auto' not in scores:scores['auto']=dict(scores[d['used']])
            decision=decide(scores,d)
            for x in ('query_z','reference_z'):decision.pop(x,None)
            if mask:
                result['excluded_label_month']=decision
            else:
                result.update(id=k,grid=grid,label=LABELS[k][1],title=LABELS[k][2],model=LABELS[k][3],actual_seconds=len(next(q for (f,v),q in traces.items() if f==k))+6,diagnostics=d,signals=scores,decision=decision)
            print(k,mask,decision.get('candidate_start'),decision.get('peak_r'),decision['verdict'],flush=True)
        outputs.mkdir(parents=True,exist_ok=True)
        (outputs/(k+'.json')).write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':run(sys.argv[1])
