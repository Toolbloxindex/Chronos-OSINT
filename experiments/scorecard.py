"""Build the aggregate benchmark table from the local evaluation logs.

No clips, dates of individual matches, raw traces, rejected peaks, local
paths or machine identifiers appear in the export. Every row accounts for
abstentions. Measurements from repeated windows remain separate by length.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ('audio', 'video', 'auto')
FIELD = ('everyday','commons','aporee','vigo','vision','visiondev','visionextra',
         'handheld','outdoor','motiondev','boots','pilot')
TRIAL = {'commons','vision','handheld','outdoor'}
NEXT = {'everyday','aporee','vigo','visionextra'}


class Scorecard:
    def __init__(self, base):
        self.base = base
        self.rows = []
        self.inputs = {}

    def fetch(self, folder, name):
        key = (Path(folder)/(name+'.json')).as_posix()
        data = (self.base/key).read_bytes()
        self.inputs[key] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    def add(self, cohort, phase, mode, seconds, criterion, negative, counts, condition=''):
        # Tuples are (issued, agreement, issued after excluding the true
        # target). Rejected leading candidates never count as a success.
        values = list(counts)
        total = len(values)
        if not total:
            raise ValueError(f'No cases for {cohort}, {phase}, {seconds}, {condition}.')
        issued = sum(bool(v[0]) for v in values)
        correct = sum(bool(v[0] and v[1]) for v in values)
        false = sum(bool(v[2]) for v in values) if negative else ''
        checked = sum(v[2] is not None for v in values) if negative else ''
        self.rows.append(dict(cohort=cohort,phase=phase,mode=mode,seconds=seconds,
                              condition=condition,criterion=criterion,total=total,
                              agree=correct,disagree=issued-correct,withheld=total-issued,
                              exclusion=negative,exclusion_trials=checked,after_exclusion=false))

    def field(self, folder, group, phase):
        records = self.fetch(folder, group+'-audit')
        if not all(r['primary'] for r in records):
            raise ValueError('Primary results only.')
        for scope in ('eu','known'):
            for channel in CHANNELS:
                def results():
                    for row in records:
                        answer = row[scope][channel]
                        deleted = row['excluded_'+scope][channel]
                        yield answer['reported'],answer['month_agrees'],deleted['reported']
                self.add(group,phase,channel,'primary','grid and calendar month',
                         'UTC month',results(),scope)

    def mics(self, folder, phase, name='microphones-test', condition=''):
        rows = self.fetch(folder,name)
        for n in sorted(set(r['length'] for r in rows)):
            part = [r for r in rows if r['length']==n and not r['negative']]
            for field,meaning in (('within5','5 s'),('within10','10 s'),('correct_day','day file')):
                self.add('microphones',phase,'audio',n,meaning,'day file',
                         ((r['full']['passed'],r['full'][field],r['excluded']['passed'])
                          for r in part),condition)
            absent = [r for r in rows if r['length']==n and r['negative']]
            self.add('no_hum',phase,'audio',n,'no time expected','',
                     ((r['full']['passed'],False,None) for r in absent),condition)

    def field_lengths(self, group):
        records = self.fetch('field-release',group+'-times')
        for n in sorted(set(r['requested'] for r in records if r['requested'])):
            for mode in CHANNELS:
                self.add(group,'duration',mode,n,'grid and calendar month','',
                         ((r['eu'][mode]['reported'],r['eu'][mode]['month_agrees'],None)
                          for r in records if r['requested']==n),'eu')

    def crowd(self, folder):
        rows = self.fetch(folder,'crowd-test')
        for n in sorted(set(r['length'] for r in rows)):
            for noise in (None,-6,0,6):
                label = 'unmixed' if noise is None else str(noise)+' dB'
                self.add('mixtures','current','audio',n,'5 s','day file',
                         ((r['full']['passed'],r['full']['within5'],r['excluded']['passed'])
                          for r in rows if r['length']==n and r['added_db']==noise),label)

    def cameras(self, folder, phase):
        for kind in ('phones','other'):
            rows = self.fetch(folder,'phones-'+kind)
            for n in sorted(set(r['length'] for r in rows)):
                for mode in CHANNELS:
                    self.add('kr_'+kind,phase,mode,n,'5 s','day',
                             ((r['full'][mode]['passed'],r['full'][mode]['within_5s'],
                               r['excluded_day'][mode]['passed']) for r in rows if r['length']==n))

    def voltage(self, folder, phase):
        rows = self.fetch(folder,'voltage-test')
        for n in sorted(set(r['length'] for r in rows)):
            for resolution in ('whole','half'):
                def results():
                    for r in rows:
                        if r['length']!=n:
                            continue
                        f = r['full'].get(resolution,{})
                        e = r.get('omitted',{}).get(resolution,{})
                        yield f.get('passed'),abs(f.get('delta',999))<=2.,e.get('passed')
                self.add('direct_voltage',phase,resolution,n,'2 s','day file',results())

    def nordic(self, folder):
        rows = self.fetch(folder,'nordic-test')
        for n in sorted(set(r['seconds'] for r in rows)):
            for mode in CHANNELS:
                self.add('nordic_meter','initial',mode,n,'5 s','surrounding day',
                         ((r['full'][mode]['passed'],r['full'][mode]['within5'],r['masked'][mode]['passed'])
                          for r in rows if r['seconds']==n))

    def us(self, folder):
        rows = self.fetch(folder,'gauge-test')
        # A sixth clip ends after 121 seconds. Count its complete available
        # recording in the primary row, then show exact durations separately.
        first = [max((r for r in rows if r['id']==ident and r['length']<=180),
                     key=lambda r:r['length']) for ident in sorted({r['id'] for r in rows})]
        self.add('north_america','current','audio','primary','UTC day','day',
                 ((r['search'].get('passed'),
                   r['search'].get('leading_start_utc','')[:10]==r['label_day'],
                   r['excluded'].get('passed',False)) for r in first),'up to 180 s')
        for n in sorted(set(r['length'] for r in rows)):
            self.add('north_america','current','audio',n,'UTC day','day',
                     ((r['search'].get('passed'),
                       r['search'].get('leading_start_utc','')[:10]==r['label_day'],
                       r['excluded'].get('passed',False)) for r in rows if r['length']==n))

    def controls(self):
        # Simulation counts are never pooled with recorded material. The
        # wrong-grid conditions have no matching recording by construction.
        short = self.fetch('', 'sharp-release')
        for n in (10,12,15,18,20,24,30,40,45):
            batch = [r for r in short if r['seconds']==n]
            if len(batch)!=200 or any(len(r['wrong'])!=3 for r in batch):
                raise ValueError(f'Incomplete synthetic tone trial at {n} seconds.')
            self.add('synthetic_tone','validation','audio',n,'5 s','',
                     ((r['all']['passed'],r['all']['correct'],None) for r in batch),'eu')
            self.add('synthetic_tone','validation','audio',n,'5 s','within 24 hours',
                     ((r['known']['passed'],r['known']['correct'],r['masked']['passed'])
                      for r in batch),'known')
            self.add('synthetic_tone','validation','audio',n,'no time expected','',
                     ((v['passed'],False,None) for r in batch for v in r['wrong']),'wrong grid')
        profiles = ('walk','mixed','offices','hall','lift','screen','pwm','dark')
        for name,phase,count,lengths,kinds in [
                ('rotation-gates','validation',22,(90,120,150,180),profiles),
                ('rotation-confirm','current',16,(150,180),('walk','mixed'))]:
            motion = self.fetch('', name)
            for n in lengths:
                for profile in kinds:
                    batch = [r for r in motion if r['seconds']==n and r['profile']==profile
                             and r['version']=='current']
                    if len(batch)!=count:
                        raise ValueError(f'Incomplete moving-camera trial at {n} seconds, {profile}.')
                    rule = 'no time expected' if profile in ('screen','pwm','dark') else '5 s'
                    self.add('synthetic_motion',phase,'video',n,rule,'source region',
                             ((r['full']['reported'],r['full']['raw'],r['missing']['reported'])
                              for r in batch),profile)

    def build(self):
        for name in FIELD:
            if name in TRIAL:
                self.field('field-live',name,'initial')
            elif name in NEXT:
                self.field('field-extra' if name=='visionextra' else 'field-release',name,'initial')
            self.field('validation',name,'current')
            if name!='visionextra':
                self.field_lengths(name)
        for folder,phase in [('field-release','initial'),('validation','current')]:
            self.mics(folder,phase)
            self.cameras(folder,phase)
        self.mics('validation','current','microphones-later','55 s offset')
        self.crowd('validation')
        self.voltage('field-release','initial')
        self.voltage('refresh2','retest')
        self.nordic('field-release')
        self.us('validation')
        self.controls()
        # All rows must use a distinct condition and sum to their total.
        keys = set()
        for r in self.rows:
            fields = ('cohort','phase','mode','condition','seconds','criterion')
            key = tuple(r[x] for x in fields)
            if key in keys or r['agree']+r['disagree']+r['withheld']!=r['total']:
                raise ValueError(str(key))
            keys.add(key)
        frozen = self.fetch('validation','protocol')
        return dict(volume_sha256=frozen['volume_sha256'],
                    matcher_sha256=hashlib.sha256(json.dumps(frozen['files'],sort_keys=True).encode()).hexdigest(),
                    inputs=self.inputs,rows=self.rows)


def export(base, dest):
    result = Scorecard(base).build()
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.with_suffix('.json').write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    with dest.with_suffix('.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(result['rows'][0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(result['rows'])
    print('Exported',len(result['rows']),'groups from',len(result['inputs']),'logs.')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=ROOT/'research')
    p.add_argument('--dest',type=Path,default=ROOT/'web/benchmarks')
    export(**vars(p.parse_args()))
