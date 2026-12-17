"""300s development extension of M1. Restart with same command after interruption."""
import os,sys,ctypes,json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from m1_probe import Stage6M2Chain,ROOT,SEEDS,HZ,LOCATION,Ocean,envelopes,peak
from m1_body import Life, MODES, INITIAL, atomic, save, restore
from ocean import Drive,N,SUB,SOURCES,BANDS,STEP
import numpy as np

OUT=ROOT/'pilot_m1_300'
T=300*HZ
def build(seed,family):
    # Identical formulas to ocean.make_drive, chunked to avoid large temporaries.
    rng=np.random.default_rng(seed)
    origin=rng.uniform(0,N,(SOURCES,2))
    vel=rng.uniform(-1.6,1.6,(SOURCES,2))
    phi=rng.uniform(0,2*np.pi,(SOURCES,2))
    a=rng.uniform(-np.pi,np.pi,(SOURCES,BANDS))
    b=rng.uniform(-6,6,(SOURCES,BANDS))
    corner=np.array([[0,0],[0,1],[1,0],[1,1]])
    ix=np.empty((T*SUB,SOURCES,4),dtype=np.int64)
    force=np.empty(ix.shape+(BANDS,),complex)
    for start in range(0,T,500):
        sl=slice(start*SUB,(start+500)*SUB)
        t=np.arange(sl.start,sl.stop)[:,None]*STEP
        pos=(origin+t[:,:,None]*vel+3*np.sin(.69*t[:,:,None]+phi))%N
        ij=(np.floor(pos).astype(int)[:,:,None,:]+corner)%N
        ix[sl]=ij[...,0]*N+ij[...,1]
        w=np.prod(1-np.abs((pos%1)[:,:,None,:]-corner),axis=-1)
        w/=np.linalg.norm(w,axis=-1,keepdims=True)
        env=envelopes(family,500,start)
        signal=np.repeat(env,SUB,axis=0)*np.exp(1j*(a+t[:,:,None]*b))
        force[sl]=w[...,None]*signal[:,:,None,:]
    def sha(n):
        h=hashlib.sha256(ix[:n].data)
        h.update(force[:n].data)
        return h.hexdigest()
    key=f'{family}_{seed}'
    ref=json.loads((ROOT/'pilot_m1b/summary.json').read_text())['rows'][key]
    if sha(600*SUB)!=ref['drive']:raise ValueError('drive prefix mismatch')
    return Drive(ix,force,sha(T*SUB))

def worker(job):
    family,seed=job
    key=f'{family}_{seed}'
    base=OUT/key
    base.mkdir(exist_ok=True)
    clock=time.perf_counter()
    d=build(seed,family)
    chain=Stage6M2Chain()
    for policy in ('A','hold','ema','frozen','online','passive','sensor'):
        path=base/(policy+'.json')
        if path.exists():
            assert json.loads(path.read_text())['drive']==d.digest
            continue
        ck=base/(policy+'.chk')
        if policy=='sensor':
            world=Ocean(True)
            raw=np.stack([world.advance(d)[LOCATION] for _ in range(T)])
            np.testing.assert_array_equal(raw[:600],np.load(ROOT/f'pilot_m1a/{key}.npy'))
            np.save(base/'sensor.npy',raw)
            r={'drive':d.digest}
        else:
            if ck.exists():
                life=restore(ck,d)
            else:
                life=Life(policy,d.digest)
                life.history=[]
            for i in range(life.step_no,T):
                life.step(chain,d)
                if i==599:
                    with np.load(ROOT/f'pilot_m1b/{key}_{policy}.npz') as ref:
                        np.testing.assert_array_equal(life.outputs,ref['ledger'])
                        np.testing.assert_array_equal(life.act,ref['action'])
                if (i+1) in (600,1500,3000,4500,6000,T):
                    life.history.append([i+1,life.reserve-INITIAL,life.ear.calls])
                    if i+1<T:save(ck,life)
                if life.death is not None:break
            r=dict(**life.report(),history=life.history,drive=d.digest)
            np.savez_compressed(base/(policy+'.npz'),ledger=life.outputs,action=life.act)
        r.update(peak=peak(),elapsed=time.perf_counter()-clock)
        atomic(path,json.dumps(r,indent=1).encode())
        if ck.exists():ck.unlink()
        print(key,policy,round(r.get('net',0),3),round(r['elapsed'],1),flush=True)
    return key

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        print(list(pool.map(worker,[(f,s) for s in SEEDS for f in ['wild','steel']])))
