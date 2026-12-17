"""M1c controlled sensory replay. Deliberately independent of closed-loop fitness."""
from m1_probe import ROOT, SEEDS, FAMILIES, HORIZON, Stage6M2Chain, FIRST_OUTPUT, peak
from m1_body import Ear, RATE, gain, UNIFORM, atomic
import json, sys, time
from pathlib import Path
import numpy as np

# Each row pools 32 frequency samples. Two learned coefficients (current gain,
# motor command), same forgetting, feedback and delay for each information arm.
class Correction:
    def __init__(self):
        self.S=np.zeros((2,2))
        self.b=np.zeros(2)
        self.pending=None

    def issue(self,t,x,pred,obs):
        if self.pending is not None:
            issued,X,old=self.pending
            assert t==issued+HORIZON
            self.S=.95*self.S+X.T@X
            self.b=.95*self.b+X.T@(obs-old)
        self.pending=(t,x,pred)
        return pred+x@np.linalg.solve(self.S+np.eye(2),self.b)


def command(rng):
    # Equal-amplitude probes in eight randomly selected bands.
    cmd=np.zeros(32)
    cmd[rng.choice(32,8,replace=False)]=1/8
    return cmd


def replay(chain,raw,seed):
    """One stream. Interventions at issue times, snapshots only at settlement."""
    rng=np.random.default_rng(seed)
    sham_rng=np.random.default_rng(seed+20000)
    copy_rng=np.random.default_rng(seed+30000)
    ear=Ear('A')
    q=UNIFORM.copy()
    cmd=UNIFORM.copy()
    q_external=UNIFORM.copy()
    norm=chain.adapter.normalizer
    cut=len(raw)//2
    assert cut%HORIZON==0
    heads={k:Correction() for k in ('true','body_only','shuffled','external','masked')}
    rows=[]
    pending=None
    for t,p in enumerate(raw):
        # Same perceived samples are used by every head. In the external replay
        # the varying envelope is entirely external; dummy actions do not drive it.
        yhat=ear.step(chain,p*gain(q))
        if t%HORIZON==0:
            if pending is not None:
                issued,forecasts=pending
                assert t-issued==HORIZON
                rows.append(dict(t=issued,**{k:float(np.mean((v-ear.y)**2))
                                            for k,v in forecasts.items()}))
            cmd=command(rng)
            ext=command(copy_rng)
            sham=sham_rng.permutation(cmd)
            if t>=FIRST_OUTPUT:
                def features(state,order):
                    return np.column_stack([np.log(gain(a))/norm.std[:32] for a in (state,order)])
                info=dict(true=features(q,cmd),shuffled=features(q,sham),body_only=features(q,UNIFORM),
                    masked=features(UNIFORM,UNIFORM),external=features(q_external,ext))
                forecasts={k:h.issue(t,info[k],yhat,ear.y.astype(float)) for k,h in heads.items()}
                pending=(t,forecasts)
            # After the midpoint, the SAME command drives another set of bands.
            applied=cmd if t<cut else np.roll(cmd,16)
        q+=RATE*(applied-q)
        q_external+=RATE*(ext-q_external)
    return rows


def report(rows):
    groups={}
    for name,lo,hi in [('normal',50,300),('changed_early',300,350),('changed_late',350,595)]:
        part=[r for r in rows if lo<=r['t']<hi]
        groups[name]={k:float(np.mean([r[k] for r in part])) for k in rows[0] if k!='t'}
        groups[name]['n']=len(part)
    return groups


def main(out):
    out.mkdir(exist_ok=False)
    start=time.perf_counter()
    chain=Stage6M2Chain()
    results={}
    for seed in SEEDS:
        for pack in FAMILIES:
            key=f'{pack}_{seed}'
            raw=np.load(ROOT/'pilot_m1a'/(key+'.npy'),allow_pickle=False)
            assert raw.shape==(600,32)
            rows=replay(chain,raw,seed)
            results[key]=report(rows)
            print(key,*(round(results[key][name]['masked']-results[key][name]['true'],5)
                        for name in results[key]),flush=True)
            atomic(out/(key+'.json'),json.dumps(rows).encode())
            atomic(out/'summary.json',json.dumps(dict(rows=results,complete=len(results)==9,
                   seconds=time.perf_counter()-start,peak_mib=peak()),indent=2).encode())

if __name__=='__main__':main(Path(sys.argv[1]))

