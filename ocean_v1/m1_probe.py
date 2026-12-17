"""M1a: paired TSL forecasts at one preselected cell. No body or reward feedback."""
from pathlib import Path
import os, sys, json, time, ctypes, hashlib
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'real_tsl'))
if os.name=='nt':
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="-1")
import numpy as np
import torch
from tsl_stream import Stage6M2Chain, FIRST_OUTPUT, HORIZON, WARMUP
from audit_s102_online_blend import run_direct_blend_rollout
from sound_bank.library_ocean import envelopes, PACKS
from ocean import Ocean, make_drive, N, HZ
from simulate import peak

SEEDS=(10501,10502,10503)
FAMILIES=('wild','steel','contrast')
LOCATION=(N//2,N//2)
SCALE=.02

def driver(family,seed,n):
    return make_drive(seed,n,n,envelopes(family,n,allow_events=family=='events'))

def sense(raw, previous, norm):
    # Fixed energy-to-power conversion, not a fit on the evaluated trajectory.
    p=raw*SCALE
    spec=np.log(p+1e-6)
    rms=np.sqrt(p.mean())
    flux=0.0 if previous is None else np.maximum(spec-previous,0.).mean()
    obs=norm.transform(np.r_[spec,np.log(max(1e-8,rms)),flux].astype('f'))
    return obs, np.float32(rms), spec

@torch.inference_mode()
def encode(chain,raw):
    features=[]
    prev=None
    for row in raw:
        obs,rms,prev=sense(row,prev,chain.adapter.normalizer)
        features.append((obs,rms))
    x=np.stack([f[0] for f in features])
    batch=torch.from_numpy(x)[None]
    keys=chain.adapter.encode(batch)[0]
    state=None
    steps=[]
    for t in range(len(raw)):
        v,state=chain.adapter.model.encode(batch[:,t:t+1],state)
        steps.append(v[0,0].numpy())
    diff=float(np.max(np.abs(steps-keys.numpy())))
    if diff>1e-5: raise RuntimeError('key mismatch')
    keys=np.array(steps)
    prior=chain.adapter.prior(torch.from_numpy(keys[:WARMUP])[None])[0].numpy().astype(float)
    return SimpleNamespace(keys=keys,targets=x[:,:32],rms=np.array([f[1] for f in features]),
        prior=prior,base_penalty=chain.base_penalty.copy(),key_diff=diff,obs=x)

def probe(chain, raw):
    enc=encode(chain,raw)
    ref=run_direct_blend_rollout(chain,enc,blend_mode='A')
    mix=run_direct_blend_rollout(chain,enc,blend_mode='online')
    if ref['ch_life']!=mix['ch_life']:raise RuntimeError('selector diverged')
    y=enc.targets.astype(float)
    smooth=y.copy()
    for t in range(1,len(y)):
        smooth[t]=.8*smooth[t-1]+.2*y[t]
    ix=slice(FIRST_OUTPUT,-HORIZON)
    def errors(p):
        return np.mean((p[ix]-y[FIRST_OUTPUT+HORIZON:])**2,axis=1)
    errs=dict(hold=errors(y),ema=errors(smooth),frozen=errors(enc.keys@enc.prior),
              base=ref['mse_base_f'],A=ref['mse_out_f'],online=mix['mse_out_f'])
    return dict(mse={k:float(v.mean()) for k,v in errs.items()},
                after2s={k:float(v[2*HZ-FIRST_OUTPUT:].mean()) for k,v in errs.items()},
                evaluated=len(ref['mse_out_f']),calls=int(sum(ref['called_f'])),
                snapshots=ref['n_snaps_end'],key_diff=enc.key_diff,
                z_rms=float(np.sqrt(np.square(enc.obs).mean())),
                outside3=float((np.abs(enc.obs)>3).mean()),max_abs_z=float(abs(enc.obs).max()))

def main(out):
    out.mkdir(exist_ok=False)
    start=time.perf_counter()
    chain=Stage6M2Chain()
    assert chain.device.type=='cpu'
    rows={}
    for family in FAMILIES+('events',):
        for seed in SEEDS:
            n=(9 if family=='events' else 24)*HZ
            d=driver(family,seed,n)
            w=Ocean(True)
            raw=np.stack([w.advance(d)[LOCATION] for _ in range(n)])
            key=f'{family}_{seed}'
            np.save(out/(key+'.npy'),raw,allow_pickle=False)
            r=probe(chain,raw)
            rows[key]=dict(**r,drive=d.digest)
            print(key,*(round(v,5) for v in r['mse'].values()),r['calls'],flush=True)
            (out/'summary.json').write_text(json.dumps(dict(rows=rows,peak_mib=peak(),
              seconds=time.perf_counter()-start,complete=len(rows)==12),indent=2),'utf8')
if __name__=='__main__':
    main(Path(sys.argv[1]))

