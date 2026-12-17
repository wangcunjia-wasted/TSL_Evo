"""Supplementary matched-life comparison of frozen champions, never used for selection."""
from concurrent.futures import ThreadPoolExecutor
from pilot4 import (key, HERE, np, torch, load, BANDS, w, frozen, name, json,
                    atomic_text, metrics, evaluate, fingerprint, submit)
from p3_core import listen
import time


def main(path):
    cfg=json.loads((path/'config.json').read_text())
    logs={}
    base,_=frozen()
    assert fingerprint(base)==cfg['frozen']
    start=time.perf_counter()
    points=[40,80,160,cfg['fork'],cfg['finish']]
    out={}
    with ThreadPoolExecutor(4) as pool:
        key_id=key(cfg['rep'],8,3,0)
        s=listen(base,submit(pool,key_id,8,BANDS[3]),BANDS[3])
        for g in points:
            state,_=load(path,g)
            for k,p in state.items():
                if '_B3_' not in k:
                    continue
                r=evaluate(p.genes[:1],s)[0]
                q=metrics(r,s.outcomes)
                q['gain']=r[:,0].tolist()
                q['champion']=p.lineage[0]['id']
                out.setdefault(k,{})[g]=q
    for k,d in out.items():
        print(k,[(g,round(x['net'],4),x['survival'],round(x['early'],3),round(x['late'],3))
                 for g,x in d.items()])
    atomic_text(path/'matched.json',dict(results=out,seed=key_id,seconds=time.perf_counter()-start,
                                       frames=sum(len(d) for d in out.values())*8*16000))


if __name__=='__main__':
    main(HERE/'runs'/'pilot4_g240_r0')
