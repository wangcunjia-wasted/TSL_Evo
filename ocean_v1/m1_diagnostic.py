"""Post-hoc, no action feedback. Separate observation error from energy allocation.
The five-frame oracle is a diagnostic, never a controller in the main experiment.
"""
from m1_probe import ROOT, Stage6M2Chain, SEEDS, FAMILIES, FIRST_OUTPUT, HORIZON, peak
from m1_body import Ear, RATE, UNIFORM, ABS, IDLE, allocation, atomic
from pathlib import Path
import numpy as np
import time, json, sys


def compare(chain,raw):
    ear=Ear("A")
    forecast=[]
    y=[]
    for p in raw:
        f=ear.step(chain,p)
        y.append(ear.y)
        forecast.append(np.zeros(32) if f is None else f)
    y=np.array(y,dtype=float)
    avg=y.copy()
    for t in range(1,len(y)):
        avg[t]=avg[t-1]*.8+.2*y[t]
    output={}
    for name,guess in dict(passive=None,hold=y,ema=avg,A=np.array(forecast),future5=np.roll(y,-5,axis=0)).items():
        q=UNIFORM.copy()
        harvested=motion=0.
        for t in range(len(raw)-HORIZON):
            g=UNIFORM if t<FIRST_OUTPUT or guess is None else allocation(chain.adapter.normalizer,guess[t])
            harvested+=.65*(q@raw[t])
            diff=RATE*(g-q)
            motion+=.01*abs(diff).sum()
            q=q+diff
        output[name]=dict(removed=harvested,cost=motion,
          net=harvested*ABS*.90-motion-IDLE*(len(raw)-HORIZON))
    return output


if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    start=time.perf_counter()
    chain=Stage6M2Chain()
    rows={}
    for family in FAMILIES:
        for seed in SEEDS:
            k=f'{family}_{seed}'
            raw=np.load(ROOT/'pilot_m1a'/(k+'.npy'),allow_pickle=False)
            rows[k]=compare(chain,raw)
            print(k,*[round(v['net'],4) for v in rows[k].values()],flush=True)
    atomic(out/'summary.json',json.dumps(dict(rows=rows,complete=len(rows)==9,peak_mib=peak(),
        seconds=time.perf_counter()-start),indent=2).encode())

