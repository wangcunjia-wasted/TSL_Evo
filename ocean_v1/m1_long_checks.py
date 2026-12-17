"""Read-only scoring on matched sensor sequences, no updates to M1 parameters."""
from m1_long import OUT,ROOT,T,SEEDS,Stage6M2Chain,atomic,ProcessPoolExecutor
from m1_action import replay
from m1_alignment import inspect
from m1_probe import encode,run_direct_blend_rollout,FIRST_OUTPUT,HORIZON
import numpy as np
import json,time

def check(key):
    folder=OUT/key
    raw=np.load(folder/'sensor.npy')
    assert raw.shape==(7500,32)
    chain=Stage6M2Chain()
    enc=encode(chain,raw)
    y=enc.targets.astype(float)
    smooth=y.copy()
    for t in range(1,T):
        smooth[t]=.8*smooth[t-1]+.2*y[t]
    def mse(p):
        return np.mean((p[FIRST_OUTPUT:-HORIZON]-y[FIRST_OUTPUT+HORIZON:])**2,axis=1)
    r=run_direct_blend_rollout(chain,enc,blend_mode='A')
    mix=run_direct_blend_rollout(chain,enc,blend_mode='online')
    assert mix['ch_life']==r['ch_life']
    errs=dict(hold=mse(y),ema=mse(smooth),frozen=mse(enc.keys@enc.prior),A=r['mse_out_f'],
        base=r['mse_base_f'],online=mix['mse_out_f'])
    old=json.loads((ROOT/'pilot_m1a/summary.json').read_text())['rows'][key]['mse']
    for k,arr in errs.items():
        assert abs(arr[:600-FIRST_OUTPUT-HORIZON].mean()-old[k])<1e-9
    times=(np.arange(len(errs['A']))+FIRST_OUTPUT)/25
    pred={}
    for lo,hi in [(0,24),(0,60),(60,120),(120,180),(180,240),(240,300),(0,300)]:
        sel=(times>=lo)&(times<hi)&(times+0.2<hi)
        pred[f'{lo}-{hi}']={k:float(v[sel].mean()) for k,v in errs.items()}
    # Match identical inputs and target frames. Late entrant still gets the normal warm-up.
    young=encode(chain,raw[6000:])
    yr=run_direct_blend_rollout(chain,young,blend_mode='A')
    ym=run_direct_blend_rollout(chain,young,blend_mode='online')
    short=dict(A=yr['mse_out_f'],online=ym['mse_out_f'],base=yr['mse_base_f'])
    matched={name:dict(old=float(errs[name][6000:].mean()),new=float(v.mean())) for name,v in short.items()}
    for name,v in short.items():
        assert len(v)==len(errs[name][6000:])==1481
    seed=int(key.split('_')[1])
    alignment=inspect(chain,raw)
    for k,metrics in alignment.items():
        np.testing.assert_allclose(metrics['mse'],pred['0-300'][k],atol=1e-7,rtol=1e-6)
    actions=replay(chain,raw,seed)
    origin=json.loads((ROOT/f'pilot_m1c/{key}.json').read_text())
    assert actions[:57]==origin[:57]
    action={}
    for lo,hi in [(2,12),(2,150),(120,150),(150,152),(152,162),(162,210),(210,240),(240,300)]:
        part=[a for a in actions if lo*25<=a['t']<hi*25]
        action[f'{lo}-{hi}']={k:float(np.mean([a[k] for a in part])) for k in part[0] if k!='t'}
    np.savez_compressed(folder/'forecast.npz',**errs,called=r['called_f'])
    atomic(folder/'actions.json',json.dumps(actions).encode())
    atomic(folder/'scores.json',json.dumps(dict(alignment=alignment,matched=matched,pred=pred,action=action,
        key_diff=enc.key_diff,calls=int(r['called_f'].sum())),indent=1).encode())
    print(key,pred['0-300'],flush=True)
if __name__=='__main__':
    jobs=[f'{f}_{s}' for s in SEEDS for f in ('wild','steel')]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(check,[k for k in jobs if not (OUT/k/'scores.json').exists()]))
