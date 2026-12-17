"""Pilot 7B-1. Each snapshot stores all populations, their parents and per-life accounts."""
from concurrent.futures import ThreadPoolExecutor
import argparse,hashlib,json,time
from collections import Counter
from pathlib import Path
import numpy as np
import p6b_evolve as prev
from p6b_evolve import (torch,HERE,POINTS,birth,frozen,chrono,calculate,scores,make_pool,finish,
                         atomic_text,save,load,file_hash)
from p7b_world import seed,ARMS,PRIOR,RES,inputs,sounds
ROOT=HERE/'runs'/'pilot7b1'

def rng(r,k,z,g,a):
    return np.random.default_rng(seed(r,k,z,g,a))

def start(r,z,a,h):
    raw=birth(80+r*3+a,z,h)['elite']
    multi,_=chrono(raw,rng(r,2,z,0,a))
    assert not multi[:,209:273].any()
    np.testing.assert_array_equal(scores(raw,h).cpu().numpy(),scores(multi,h).cpu().numpy())
    return multi

def schedule(r,z,g,a):
    delta=rng(r,3,z,g,a).standard_normal((26,1089)).astype(np.float32)
    sd=np.full(1089,.035,np.float32)
    sd[208]=.04
    sd[209:273]=.08
    delta*=sd
    delta*=np.array([.3,1,2.5]*8+[.3,.3],np.float32)[:,None]
    return (delta,rng(r,4,z,g,a).permutation(8),rng(r,5,z,g,a).permutation(56),
            rng(r,6,z,g,a).permutation(8)[:2],rng(r,7,z,g,a).permutation(8))

def metadata(base,r,smoke):
    d=prev.metadata(base,r,smoke)
    d.update(resources=list(RES),priors={k:list(v) for k,v in PRIOR.items()},
             arms=list(ARMS),streams='480M; paired exogenous weather and uniforms; independent founders and proposals')
    d['files'].update({name:file_hash(HERE/name) for name in ['p7b_world.py','p7b_evolve.py']})
    return d

def plan_groups(a,z,g,fork):
    lab=ARMS[a]+'_B'+str(z)
    yield lab,lab, bool(g and z and g%4==0)
    if z==3 and g>fork:
        yield lab+'_stop',lab if g==fork+1 else lab+'_stop',False

def ancestors(group,old,donors):
    lookup={m['id']:m['founder'] for pop in (old,donors[0] if donors else None)
            if pop is not None for m in pop.lineage}
    for m in group.lineage:
        m['founder']=lookup[m['parent']] if m['parent'] and 'founder' not in m else m.get('founder',m['id'])
    return Counter(m['founder'] for m in group.lineage)

@torch.inference_mode()
def evolve(base,r,smoke=False):
    cfg=metadata(base,r,smoke)
    path=ROOT/('smoke_v1' if smoke else f'r{r}')
    path.mkdir(exist_ok=True,parents=True)
    lock=path/'config.json'
    if lock.exists():
        assert json.loads(lock.read_text())==cfg
    else:atomic_text(lock,cfg)
    first=0
    while (path/f'g{first:02d}.npz').exists():first+=1
    if first>cfg['finish']:return
    print('start',r,first,time.strftime('%H:%M:%S'),flush=True)
    state={};records={}
    with ThreadPoolExecutor(2) as pool:
        if first:
            state,log=load(path,first-1)
            records=log['records']
        else:
            init={(a,z):start(r,z,a,s.latent) for z,a,s in sounds(base,inputs(pool,r,0,2,cfg['rounds'],0))}
        jobs=inputs(pool,r,first,cfg['lives'],cfg['rounds'])
        for g in range(first,cfg['finish']+1):
            tic=time.perf_counter()
            stream=list(sounds(base,jobs))
            if g<cfg['finish']:
                jobs=inputs(pool,r,g+1,cfg['lives'],cfg['rounds'])
            audio=time.perf_counter()-tic
            nxt={};logs={};ledgers={}
            for z,a,s in stream:
                plan=schedule(r,z,g,a)
                for k,origin,migrate in plan_groups(a,z,g,cfg['fork']):
                    old=state.get(origin)
                    donors=None
                    if migrate:
                        upstream=ARMS[a]+'_B'+str(z-1)
                        donors=state[upstream],records[upstream]['rank']
                    x,inc=make_pool(old,plan,donors) if g else (init[a,z],{})
                    req=(scores(x,s.latent)>0).cpu().numpy()
                    sel,rec,ledgers[k]=calculate(req,s,z,RES[z],plan)
                    nxt[k]=finish(k,g,x,old,inc,sel)
                    counts=ancestors(nxt[k],old,donors)
                    assert all(v.startswith(ARMS[a]) for v in counts)
                    logs[k]=dict(rec,line=nxt[k].lineage,incoming=inc,founder_count=len(counts),
                                 largest=max(counts.values())/8,events=np.bincount(s.outcomes.ravel(),minlength=3).tolist(),
                                 hash=hashlib.sha256(x.tobytes()).hexdigest(),stream=seed(r,1,z,g))
                    time.sleep(.035)
            dt=time.perf_counter()-tic
            save(path,g,nxt,logs,ledgers,dt,audio)
            state,records=nxt,logs
            if g%8==0 or g<4 or smoke:
                print('rep',r,'gen',g,round(dt,2),time.strftime('%H:%M:%S'),
                      [(k,v['hits'],v['alive'],v['founder_count']) for k,v in logs.items() if '_B3' in k],flush=True)
    print('done',r,time.strftime('%H:%M:%S'),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--reps',type=int,nargs='+',default=[0,1,2],choices=[0,1,2])
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    base,_=frozen()
    for rep in ([0] if args.smoke else args.reps):
        evolve(base,rep,args.smoke)
