"""M1b: no evolution. Six policies in separate, paired copies of one sea."""
from m1_probe import (ROOT, HORIZON, FIRST_OUTPUT, Stage6M2Chain, SEEDS,FAMILIES,HZ,
                      LOCATION, driver, Ocean, peak)
from m1_stream import Ear
from ocean import N, BANDS, power
from pathlib import Path
import math, time, pickle, os, sys, json, hashlib
import numpy as np

MODES=('passive','hold','ema','frozen','A','online')
INITIAL=8.
IDLE=.01
RATE=1-math.exp(-1/5)
UNIFORM=np.ones(BANDS)/BANDS
ABS=.78
RAD=.4
CELL=LOCATION[0]*N+LOCATION[1]

def allocation(norm,forecast):
    logits=forecast*norm.std[:32]+norm.mean[:32]
    p=np.maximum(np.exp(np.clip(logits,-24,12))-1e-6,0.)
    return p/p.sum() if p.sum()>0 else UNIFORM.copy()

def gain(q):
    return .5+16*q

class Life:
    def __init__(self,mode,drive_hash):
        if mode not in MODES:raise ValueError(mode)
        self.drive_hash=drive_hash
        self.mode=mode
        self.world=Ocean(True)
        self.ear=Ear(mode)
        self.q=UNIFORM.copy()
        self.reserve=INITIAL
        self.removed=self.heat=self.radiated=self.motion=0.
        self.err=0.
        self.step_no=0
        self.death=None
        self.echo=np.zeros(BANDS)
        self.outputs=[]
        self.act=[]

    def step(self,chain,d):
        if d.digest!=self.drive_hash:raise ValueError('unpaired drive')
        w=self.world
        raw=w.advance(d)[LOCATION]
        if self.death is not None:
            self.step_no+=1
            return
        heard=raw*gain(self.q)
        pred=self.ear.step(chain,heard)
        target=UNIFORM if self.mode=='passive' or self.step_no<FIRST_OUTPUT else allocation(chain.adapter.normalizer,pred)
        # Only the OLD allocation can collect this frame. The new action starts next frame.
        take=.65*self.q
        removed=raw*take
        gross=float(removed.sum())
        self.removed+=gross
        cell=w.z[CELL]
        cell*=np.sqrt(1-take)
        next_q=self.q+RATE*(target-self.q)
        motion=.01*np.abs(next_q-self.q).sum()
        spend=min(self.reserve+ABS*gross,IDLE+motion)
        self.motion+=motion
        self.reserve+=ABS*gross-spend
        self.heat+=(1-ABS)*gross+spend
        # An outward pulse spends 10% of the absorbed energy. Quadrature addition
        # gives an exact, nonnegative energy increment without a phase oracle for the ear.
        cost=min(self.reserve,.10*ABS*gross)
        self.reserve-=cost
        self.heat+=(1-RAD)*cost
        emit=RAD*cost*self.q
        self.radiated+=float(emit.sum())
        phase=np.divide(cell,abs(cell),where=abs(cell)>0,out=np.ones_like(cell))
        cell+=1j*phase*np.sqrt(emit)
        w.energy+=float(power(cell).sum()-raw.sum())
        if self.reserve<=1e-12:self.death=self.step_no
        balance=w.energy+self.reserve+self.heat+w.dissipated-w.work-INITIAL
        self.err=max(self.err,abs(balance))
        if abs(balance)>1e-7 or not np.isfinite(balance):raise ArithmeticError('body+field energy drift')
        self.outputs.append([self.reserve,gross,motion,float(emit.sum()),float(w.energy)])
        self.act.append(target.copy())
        self.q=next_q
        self.step_no+=1

    def report(self):
        w=self.world
        return dict(net=self.reserve-INITIAL,removed=self.removed,heat=self.heat,motion=self.motion,
            radiated=self.radiated,work=w.work,died=self.death,max_residual=self.err,
            calls=self.ear.calls,snapshots=len(self.ear.slots),writes=len(getattr(getattr(self.ear,'model',None),'writes',[])),
            trace_hash=hashlib.sha256(np.asarray(self.outputs).tobytes()+np.asarray(self.act).tobytes()).hexdigest())

def atomic(file, data):
    tmp=file.with_suffix(file.suffix+'.tmp')
    with tmp.open('wb') as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(file)

def save(file,life):
    atomic(file,pickle.dumps(life,protocol=5))

def restore(file,d):
    """Trusted local checkpoints only. External drive supplied again and hash checked."""
    state=pickle.loads(file.read_bytes())
    if state.drive_hash!=d.digest:raise ValueError('checkpoint drive mismatch')
    return state

def run(out):
    out.mkdir(exist_ok=False)
    start=time.perf_counter()
    chain=Stage6M2Chain()
    rows={}
    n=24*HZ
    for i,seed in enumerate(SEEDS):
        for family in FAMILIES:
            key=f'{family}_{seed}'
            d=driver(family,seed,n)
            rows[key]=dict(drive=d.digest,arms={})
            for mode in MODES[i:]+MODES[:i]:
                life=Life(mode,d.digest)
                for _ in range(n):life.step(chain,d)
                r=life.report()
                rows[key]['arms'][mode]=r
                np.savez_compressed(out/(key+'_'+mode+'.npz'),ledger=life.outputs,action=life.act)
                print(key,mode,round(r['net'],6),'calls',r['calls'],flush=True)
                atomic(out/'summary.json',json.dumps(dict(rows=rows,seconds=time.perf_counter()-start,
                    complete=sum(len(v['arms']) for v in rows.values())==54,peak_mib=peak()),indent=2).encode())
if __name__=='__main__':run(Path(sys.argv[1]))

