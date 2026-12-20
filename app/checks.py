"""Exploratory rejection rules, not calibrated authentication probabilities."""
from datetime import timedelta
import numpy as np
from scipy import ndimage as ndi


def rho(x,y):
    if min(np.std(x),np.std(y))<1e-10:
        return 0.
    return float(np.corrcoef(x,y)[0,1])


def assess(q, ranked, diagnostics, mode, offset=0):
    if not ranked:
        return {'verdict':'insufficient','reasons':['No usable reference windows']}
    score,when,r,_ = ranked[0]
    other = next((v for v in ranked[1:] if abs((v[1]-when).total_seconds())>30),None)
    half = len(q)//2
    halves = [rho(q[:half],r[:half]),rho(q[half:],r[half:])]
    residual = lambda x: x-ndi.gaussian_filter1d(x,6.)
    fine = rho(residual(q),residual(r))
    gap = score-other[0] if other else None
    reasons = []
    used = diagnostics.get('used') if mode=='auto' else mode
    if len(q)+6<90:
        reasons.append('Shorter than 90 seconds')
    if score<.92:
        reasons.append('Weak peak')
    if gap is None or gap<.02:
        reasons.append('No clear margin over a distant alternative')
    if min(halves)<.75:
        reasons.append('Poor fit in part of the recording')
    if fine<.65:
        reasons.append('Weak agreement on faster fluctuations')
    if used in ('audio','double') and diagnostics.get('tone_contrast_db',-200)<10:
        reasons.append('Weak electrical tone')
    when = when-timedelta(seconds=offset)
    return dict(verdict='insufficient' if reasons else 'candidate',
                candidate_start=when.isoformat(sep=' '),
                peak_r=round(score,6), margin=round(gap,6) if gap is not None else None,
                runner_up=(other[1]-timedelta(seconds=offset)).isoformat(sep=' ') if other else None,
                halves=[round(h,5) for h in halves], fine_r=round(fine,5), reasons=reasons)


def decide(results, diagnostics):
    """Raise a disagreement flag if both usable traces do not pick the same time.
    Added after a failed missing-date control. An exploratory rule, never proof.
    """
    from datetime import datetime
    if 'auto' not in results:
        return {'verdict':'insufficient','reasons':['No usable trace']}
    decision = dict(results['auto'])
    decision['reasons'] = list(decision['reasons'])
    used = diagnostics.get('used')
    if used == 'both':
        names = ('audio','video','auto')
        picks = [datetime.fromisoformat(results[k]['candidate_start']) for k in names
                 if k in results and results[k].get('candidate_start')]
        if len(picks)!=3 or (max(picks)-min(picks)).total_seconds()>5:
            decision['reasons'].append('Audio and video chose different times')
    elif used=='video' and diagnostics.get('tone_contrast_db',-200)>=10 and diagnostics.get('av_agreement',1)<.55:
        decision['reasons'].append('A strong tone disagrees with the video')
    if decision['reasons']:
        decision['verdict']='insufficient'
    return decision
