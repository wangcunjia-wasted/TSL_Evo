"""Post-hoc controller diagnostic on the original open-loop spectra.
Predictions are issued before looking up the reference target. Nothing trains here.
"""
from m1_probe import ROOT, Stage6M2Chain, FAMILIES, SEEDS, HORIZON, FIRST_OUTPUT
from m1_body import Ear, allocation, atomic
import json, sys, time
import numpy as np
from pathlib import Path

def inspect(chain,raw):
    ear=Ear('A')
    pred=[]
    for t,p in enumerate(raw):
        a=ear.step(chain,p)
        if t>=FIRST_OUTPUT:
            pred.append([ear.y.astype(float), ear.ema.copy(), a])
    s=np.asarray(pred)
    assert len(s)==len(raw)-FIRST_OUTPUT
    future=raw[FIRST_OUTPUT+HORIZON:]
    mass=future.sum(1,keepdims=True)
    actual=future/np.maximum(mass,1e-15)
    order=np.argsort(actual,axis=1)
    results={}
    for i,key in enumerate(('hold','ema','A')):
        forecast=s[:-HORIZON,i]
        observed=s[HORIZON:,0]
        se=(forecast-observed)**2
        q=np.stack([allocation(chain.adapter.normalizer,row) for row in forecast])
        ordered=np.take_along_axis(se,order,axis=1)
        results[key]=dict(mse=float(se.mean()),weak24=float(ordered[:,:24].mean()),
            strong8=float(ordered[:,24:].mean()),power_weighted_mse=float((se*actual).sum(1).mean()),
            allocated_to_strong8=float(np.take_along_axis(q,order[:,24:],axis=1).sum(1).mean()),
            concentration=float((q*q).sum(1).mean()),mean_overlap=float((q*actual).sum(1).mean()),
            power_overlap=float((q*future).sum()/mass.sum()))
    return results

if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    t0=time.perf_counter()
    chain=Stage6M2Chain()
    rows={}
    for family in FAMILIES:
        for seed in SEEDS:
            k=f'{family}_{seed}'
            raw=np.load(ROOT/'pilot_m1a'/(k+'.npy'),allow_pickle=False)
            rows[k]=inspect(chain,raw)
    atomic(out/'summary.json',json.dumps(dict(rows=rows,complete=len(rows)==9,seconds=time.perf_counter()-t0),
        indent=2).encode())
    for policy in ('hold','ema','A'):
        print(policy,{k:round(np.mean([v[policy][k] for v in rows.values()]).item(),5)
            for k in rows['wild_10501'][policy]})

