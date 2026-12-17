"""Audit the finished small pilot. Reconstruct energy, action and prediction summaries."""
import json
from pathlib import Path
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
def load(s):
    d=json.loads((ROOT/f'pilot_m1{s}/summary.json').read_text(encoding='utf8'))
    if not d['complete']: raise ValueError('incomplete: '+s)
    return d
def mean(rows,k):
    return float(np.mean([r[k] for r in rows]))

def review():
    a,b,c,d,e=[load(x) for x in ('a','b','c','_diag','_align')]
    main={k:v for k,v in a['rows'].items() if not k.startswith('events')}
    assert len(main)==9 and all(set(m['rows'])==set(main) for m in (b,c,d,e))
    actions=('passive','hold','ema','frozen','A','online')
    result={}
    for key,r in main.items():
        life=b['rows'][key]
        assert life['drive']==r['drive'] and set(life['arms'])==set(actions)
        for arm,x in life['arms'].items():
            with np.load(ROOT/'pilot_m1b'/f'{key}_{arm}.npz') as f:
                trace,act=f['ledger'],f['action']
            assert trace.shape==(600,5) and act.shape==(600,32)
            assert np.all(np.isfinite(trace)) and (act>=0).all()
            np.testing.assert_allclose(act.sum(1),1.,atol=1e-12,rtol=0)
            assert hashlib.sha256(trace.tobytes()+act.tobytes()).hexdigest()==x['trace_hash']
            assert x['died'] is None
            gross=trace[:,1]
            motion=trace[:,2]
            np.testing.assert_allclose(8+np.cumsum(gross*.78*.9-.01-motion),trace[:,0],rtol=0,atol=1e-9)
            assert abs(x['net']-trace[-1,0]+8)<1e-10
            assert abs(x['net']+trace[-1,4]+x['heat']-x['removed']-trace[-1,4]+x['radiated'])<1e-8
            assert x['max_residual']<1e-7
        for name,m in e['rows'][key].items():
            assert abs(m['mse']-r['mse'][name])<1e-9
            assert abs((m['strong8']+3*m['weak24'])/4-m['mse'])<1e-10
        blocks=json.loads((ROOT/'pilot_m1c'/(key+'.json')).read_text())
        assert [i['t'] for i in blocks]==list(range(15,595,5))
        for name,lo,hi in [('normal',50,300),('changed_early',300,350),('changed_late',350,595)]:
            z=[i for i in blocks if lo<=i['t']<hi]
            for k,v in c['rows'][key][name].items():
                if k!='n': assert abs(mean(z,k)-v)<1e-10
    for name,rows in [('common',list(main.values())),('events',[v for k,v in a['rows'].items() if k not in main])]:
        result[name]={}
        for arm in rows[0]['mse']:
            result[name][arm]={'mse':mean([x['mse'] for x in rows],arm),
              'after2s':mean([x['after2s'] for x in rows],arm),
              'A_wins':sum(x['mse']['A']<x['mse'][arm]-1e-10 for x in rows)}
    lives=list(b['rows'].values())
    result['body']={}
    for arm in actions:
        q=[row['arms'][arm] for row in lives]
        result['body'][arm]={k:mean(q,k) for k in ('net','motion','removed','calls','writes')}
        result['body'][arm].update(A_wins=sum(row['arms']['A']['net']>row['arms'][arm]['net']+1e-9 for row in lives),
           A_ties=sum(abs(row['arms']['A']['net']-row['arms'][arm]['net'])<=1e-9 for row in lives))
    result['max_residual']=max(x['max_residual'] for v in lives for x in v['arms'].values())
    result['action']={}
    for stage in ('normal','changed_early','changed_late'):
        q=[v[stage] for v in c['rows'].values()]
        result['action'][stage]={k:mean(q,k) for k in q[0]}
        result['action'][stage]['wins']={k:sum(r['true']<r[k] for r in q) for k in ('masked','shuffled','external','body_only')}
    result['diag']={k:mean([v[k] for v in d['rows'].values()],'net') for k in next(iter(d['rows'].values()))}
    result['alignment']={k:{metric:mean([r[k] for r in e['rows'].values()],metric) for metric in vals}
                          for k,vals in next(iter(e['rows'].values())).items()}
    result['per_world']={k:{arm:r['net'] for arm,r in v['arms'].items()} for k,v in b['rows'].items()}
    result['main_quality']=dict(max_key_diff=max(v['key_diff'] for v in main.values()),mean_outside3=mean(list(main.values()),'outside3'),
        calls=sum(r['calls'] for r in main.values()))
    result['runtime']={k:(v['seconds'],v.get('peak_mib')) for k,v in zip(('common','body','action','diagnostic','alignment'),(a,b,c,d,e))}
    result['code']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*m1*.py')}
    (ROOT/'m1_results.json').write_text(json.dumps(result,indent=2),'utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('code','per_world','events')},indent=1))

if __name__=='__main__':review()

