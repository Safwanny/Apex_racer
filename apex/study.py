"""Headless comparison of spatial speed plans and local policy corrections."""
import argparse
import csv
import numpy as np
from . import ROOT
from .trial import Trial
from .planning import race_plan
from .circuits import TRAIN08, VALID08, UNSEEN08
from .steering import high_speed
from .car import CONTROL

OUT = ROOT / 'results/gp10'
GROUPS = {'train': TRAIN08, 'val': VALID08, 'test': UNSEEN08,
          'all': (*TRAIN08, *VALID08, *UNSEEN08)}

def lap(name, method, a, b, laps=1):
    t = Trial(name, 'mpc08', clean=True)
    if method.startswith('cem'):
        import json
        from .residual import residual
        t.pilot.plan = residual(name,json.loads((OUT/method/'weights.json').read_text()),a,threshold=b or .023)
    elif method == 'speed':
        t.pilot.plan = race_plan(name, 0., a, b)
    else:
        from .study_policy import install
        install(t, name, method, a, b)
    while not t.outcome:
        t.step(continuous=len(t.results)+1 < laps)
    f = np.asarray(t.frames)
    row = dict(track=name, method=method, a=a, b=b, outcome=t.outcome, strikes=t.strikes,
               seconds=t.results[-1]["seconds"], pedal=float(np.sqrt(np.mean(np.diff(f[:,6])**2))/CONTROL),
               **high_speed(f))
    return row, f

def run(tag, names, method, a, b, laps=1):
    folder = OUT / tag
    folder.mkdir(exist_ok=False, parents=True)
    with (folder/'results.csv').open('w') as stream:
        writer = None
        for n in names:
            r, f = lap(n, method, a, b, laps)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=r)
                writer.writeheader()
            writer.writerow(r)
            stream.flush()
            np.savez_compressed(folder/f'{n}.npz',frames=f,track=n,outcome=r["outcome"],driver=method)
            print(tag,n,r['outcome'],r['seconds'],round(r['fast_rate_deg_s'],2),flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('group',choices=GROUPS)
    p.add_argument('method')
    p.add_argument('params',nargs='+')
    p.add_argument('--laps',type=int,default=1)
    args = p.parse_args()
    for pair in args.params:
        run(f'{args.method}-{pair}-{args.group}-{args.laps}',GROUPS[args.group],args.method,
            *map(float,pair.split(',')),laps=args.laps)
