"""Verify and summarize the paired M1 extension. Run after m1_long_checks.py."""
import json, hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'pilot_m1_300'
MODES=('A','hold','ema','passive','frozen','online')
KEYS=[f'{family}_{seed}' for family in ('wild','steel') for seed in (10501,10502,10503)]
def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def verify(key,mode):
    folder=OUT/key
    r=read(folder/(mode+'.json'))
    with np.load(folder/(mode+'.npz')) as track,np.load(ROOT/f'pilot_m1b/{key}_{mode}.npz') as prev:
        ledger=track['ledger']
        action=track['action']
        assert r['died'] is None and ledger.shape==(7500,5) and action.shape==(7500,32)
        assert hashlib.sha256(ledger.tobytes()+action.tobytes()).hexdigest()==r['trace_hash']
        for name in ('ledger','action'):
            np.testing.assert_array_equal(track[name][:600],prev[name])
        assert np.isfinite(ledger).all() and np.min(action)>=0
        np.testing.assert_allclose(action.sum(axis=1),1,atol=1e-10,rtol=0)
        reserve=8+np.cumsum(.78*.9*ledger[:,1]-.01-ledger[:,2])
        np.testing.assert_allclose(ledger[:,0],reserve,atol=1e-8,rtol=0)
        assert [h[0] for h in r['history']]==[600,1500,3000,4500,6000,7500]
        for n,net,calls in r['history']:
            assert abs(reserve[n-1]-8-net)<1e-8
        assert abs(reserve[-1]-8-r['net'])<1e-8 and r['max_residual']<1e-7
        assert r['calls']==r['history'][-1][2]
    return r

def compare(x,y,lower=False):
    a,b=np.mean(x),np.mean(y)
    return dict(mean=float(a),ref=float(b),delta_pct=float(100*(a/b-1)),
                wins=int(sum(u<v if lower else u>v for u,v in zip(x,y))))

def aggregate(rows):
    scores=[v['scores'] for v in rows]
    result={}
    for section,main in [('pred','A'),('action','true')]:
        result[section]={}
        for w,fields in scores[0][section].items():
            def values(k):return [v[section][w][k] for v in scores]
            result[section][w]={k:compare(values(main),values(k),True) for k in fields if k!=main}
    def matched(k,which):return [v['matched'][k][which] for v in scores]
    result['matched']={k:compare(matched(k,'old'),matched(k,'new'),True) for k in scores[0]['matched']}
    result['net']={}
    for start,end in [(0,24),(0,300)]+[(i,i+60) for i in range(0,300,60)]:
        def net(mode):
            for row in rows:
                points={t//25:n for t,n,c in row['body'][mode]['history']}
                points[0]=0
                yield points[end]-points[start]
        a=list(net('A'))
        result['net'][f'{start}-{end}']={k:compare(a,list(net(k))) for k in MODES[1:]}
    return result

def main():
    data={}
    for key in KEYS:
        folder=OUT/key
        body={mode:verify(key,mode) for mode in MODES}
        assert all(v['drive']==read(folder/'sensor.json')['drive'] for v in body.values())
        np.testing.assert_array_equal(np.load(folder/'sensor.npy')[:600],np.load(ROOT/f'pilot_m1a/{key}.npy'))
        scores=read(folder/'scores.json')
        with np.load(folder/'forecast.npz') as errors:
            for k,v in scores['pred']['0-300'].items():
                assert len(errors[k])==7481 and abs(errors[k].mean()-v)<1e-10
            for k,v in scores['matched'].items():
                assert abs(errors[k][6000:].mean()-v['old'])<1e-10
        data[key]=dict(body=body,scores=scores)
    stats={f:aggregate([v for key,v in data.items() if key.startswith(f)]) for f in ('wild','steel','')}
    stats['all']=stats.pop('')
    (ROOT/'M1_300_RESULTS.json').write_text(json.dumps(dict(rows=data,summary=stats),indent=2,allow_nan=False),'utf8')
    for section,windows in stats['all'].items():
        for w,controls in windows.items():
            if section=='matched': print(w,controls);continue
            print(section,w,' '.join(f"{k} {u['delta_pct']:+.2f}%/{u['wins']}" for k,u in controls.items()))
if __name__=='__main__':main()
