"""No neural calls. Validate and export the complete paired candidate diagnostics."""
from pathlib import Path
import hashlib
import json
import csv
import numpy as np
from p6_physics import ARMS,COSTS,SCALES,UNIT,proposals,mutants

HERE=Path(__file__).resolve().parent
ROOT=HERE/'runs'/'pilot6_a'


def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf8'))


def sha(x):
    return hashlib.sha256(x).hexdigest()


def save(name,obj):
    (ROOT/name).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')


def table(name,rows):
    if rows:
        with (ROOT/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def quantile(v):
    return np.quantile(v,[.05,.5,.95]).tolist()


def get(data,prefix):
    return {k[len(prefix)+1:]:v for k,v in data.items() if k.startswith(prefix+'_')}


def paired_rows(data,doc,a,p,x,mask):
    if not mask.any():
        assert not any(doc['passes'][a])
        return []
    y=data['new_y']
    assert y.shape==(8,100)
    n=get(data,'n_'+a)
    s=get(data,'w_'+a)
    q=get(data,'new_parent')
    swp=get(data,'swap_parent')
    ids=np.flatnonzero(mask)
    assert np.array_equal(ids,n['idx']) and np.array_equal(ids,s['idx'])
    np.testing.assert_array_equal(x['norm'][ids],n['norm'])
    rows=[]
    passed=np.zeros((len(ids),3),bool)
    for h,j in enumerate(ids):
        i=j//96
        delta=n['late'][h]-s['late'][h]
        extra=n['late'][h]-q['late'][i]
        def recall(pack,id,field,code):
            return float(pack[field][id].sum()/np.sum(y==code))
        for ci,c in enumerate(COSTS):
            old=(x['pay'][j,ci]-p['pay'][i,ci]).sum()
            d=n['pay'][h,ci]-q['pay'][i,ci]
            cue=delta.sum()/np.sum(y==1)
            ok=old>0 and d.sum()>0 and extra.sum()>0 and cue>=.10
            passed[h,ci]=ok
            rows.append(dict(rep=doc['rep'],generation=doc['g'],arm=a,seat=int(i+1),variant=int(j%96+1),
               cost=c,scale=round(float(SCALES[j%96]),1),norm=float(n['norm'][h]),
               screen_dlate=int(x['late'][j].sum()-p['late'][i].sum()),
               screen_dopens=int(x['opens'][j].sum()-p['opens'][i].sum()),
               screen_dnet=float(old/(400*UNIT)),
               screen_net=float(x['pay'][j,ci].sum()/(400*UNIT)),
               screen_alive=int((x['death'][j,ci]<0).sum()),
               parent_net=float(q['pay'][i,ci].sum()/(800*UNIT)),
               net=float(n['pay'][h,ci].sum()/(800*UNIT)),dnet=float(d.sum()/(800*UNIT)),
               wins=int((d>0).sum()),parent_alive=int((q['death'][i,ci]<0).sum()),
               alive=int((n['death'][h,ci]<0).sum()),early=recall(n,h,'early',0),
               parent_early=recall(q,i,'early',0),lost_early=int(n['lost_early'][h].sum()),
               late=recall(n,h,'late',1),parent_late=recall(q,i,'late',1),
               swap_late=recall(s,h,'late',1),parent_swap_late=recall(swp,i,'late',1),
               late_cue_gap=float(cue),late_cue_wins=int((delta>0).sum()),
               late_added=int(extra.sum()),opens=int(n['opens'][h].sum()),
               d_open_per_100=float((n['opens'][h]-q['opens'][i]).sum()/8),
               false_rate=recall(n,h,'false_rounds',2),parent_false=recall(q,i,'false_rounds',2),
               d_false=recall(n,h,'false_rounds',2)-recall(q,i,'false_rounds',2),
               confirmed=bool(ok)))
    np.testing.assert_array_equal(passed,data['passed_'+a])
    assert passed.sum(0).tolist()==doc['passes'][a]
    return rows


def inspect(doc):
    r,g=doc['rep'],doc['g']
    f=ROOT/f'r{r}_g{g}.npz'
    assert sha(f.read_bytes())==doc['data']
    src=ROOT.parent/f'pilot4_g240_r{r}'/f'g{g:02d}.npz'
    assert sha(src.read_bytes())==doc['source']
    with np.load(src,allow_pickle=False) as orig:
        parent=orig['elite_B3_stop' if g==256 else 'elite_B3_on']
    delta=proposals(r)
    assert sha(parent.tobytes())==doc['parent'] and sha(delta.tobytes())==doc['delta']
    with np.load(f,allow_pickle=False) as data:
        data=dict(data)
    p=get(data,'parent')
    y=data['y']
    assert y.shape==(4,100)
    assert np.all(p['pay'][:,1]-p['pay'][:,0]==756*p['opens'])
    out=dict(rep=r,g=g,seed=doc['screen_seed'],initial=sha(y.tobytes()),
             early=float(p['early'].sum()/(8*(y==0).sum())),late=float(p['late'].sum()/(8*(y==1).sum())),
             false_rate=float(p['false_rounds'].sum()/(8*(y==2).sum())),
             net=(p['pay'].mean((0,2))/(UNIT*100)).tolist(),alive=(p['death']<0).sum((0,2)).tolist(),
             groups={})
    confirmations=[]
    for a in ARMS:
        # M0 is also a prefix of M0_half; use only the exact field names.
        x=get(data,'s_'+a)
        idx=x['idx']
        assert np.array_equal(idx,np.arange(768))
        i=idx//96
        z=mutants(parent,delta,a,i,idx%96)
        np.testing.assert_array_equal(np.linalg.norm(z-parent[i],axis=1),x['norm'])
        counts={k:(x[k]-p[k][i]).sum(1) for k in ('early','late','opens','false_rounds')}
        dl,op=counts['late'],counts['opens']
        mask=(dl>=5)&(op<=100)
        assert int(mask.sum())==doc['candidates'][a]
        assert np.all(x['lost_early']<=p['early'][i])
        assert np.all(x['pay'][:,1]-x['pay'][:,0]==756*x['opens'])
        assert np.all(x['pay'][:,2]-x['pay'][:,0]==1218*x['opens'])
        assert np.all((x['death']==-1)|(x['death']>0))
        assert np.all(x['death']<=100)
        diff=(x['pay']-p['pay'][i]).sum(2)
        zero=x['different_open'].sum(1)==0
        assert np.all(diff[zero]==0)
        np.testing.assert_array_equal(x['death'][zero],p['death'][i][zero])
        more=dl>=5
        metrics=dict(n=len(dl),norm=quantile(x['norm']),zero=int(zero.sum()),
              request_zero=int((x['different_request'].sum(1)==0).sum()),
              action_change=float(x['different_open'].sum()/(768*64000)),
              request_change=float(x['different_request'].sum()/(768*64000)),
              early_lost=int(x['lost_early'].sum()),early_possible=int(p['early'].sum()*96),
              lost_any=int((x['lost_early'].sum(1)>0).sum()),
              false_rate=float(x['false_rounds'].sum()/(768*(y==2).sum())),
              delta_false=quantile(counts['false_rounds']/(y==2).sum()),
              differences={k:quantile(v) for k,v in counts.items()},
              late5=int(more.sum()),min_open_delta=int(op[more].min()) if more.any() else None,
              best_late_under_cap=int(dl[op<=100].max()) if np.any(op<=100) else None,
              candidates=int(mask.sum()),
              prices=[])
        metrics['candidates_per_scale']=[int(mask.reshape(8,3,32)[:,k].sum()) for k in range(3)]
        for j,c in enumerate(COSTS):
            metrics['prices'].append(dict(cost=c,net=quantile(x['pay'][:,j].sum(1)/(400*UNIT)),
                dnet=quantile(diff[:,j]/(400*UNIT)),survival=int((x['death'][:,j]<0).sum()),
                wins=int((diff[:,j]>0).sum()),late5_wins=int((more&(diff[:,j]>0)).sum()),
                screen_wins=int((mask&(diff[:,j]>0)).sum()),confirmed=doc['passes'][a][j]))
        out['groups'][a]=metrics
        confirmations.extend(paired_rows(data,doc,a,p,x,mask))
    return out,confirmations


def crowd():
    rows=[]
    for r in range(3):
        d=read(f'crowd_{r}.json')
        assert len(d['rows'])==16 and d['birth_frames']==1024000
        for z in d['rows']:
            for mode in ('panel','archive'):
                x=z[mode]
                assert x['36']['net']<=x['80']['net']+1e-10
                assert sum(sum(t) for t in x['overlap'].values())==x['food']
                rows.append(dict(rep=r,g=z['g'],zone=z['z'],mode=mode,opens=x['opens'],
                    claimed=x['claimed'],crowded=x['crowded'],food=x['food'],
                    solo_net=x['80']['net'],pool_net=x['36']['net'],
                    over_silence=x['36']['over_silence'],solo_alive=x['80']['alive_count'],
                    pool_alive=x['36']['alive_count'],solo_extinct=x['80']['extinct'],
                    pool_extinct=x['36']['extinct'],lives=x['lives']))
    return rows


def main():
    cfg=read('config.json')
    for f,h in cfg['hashes'].items():
        assert sha((HERE/f).read_bytes())==h
    docs=read('manifest.json')
    details,checks=[],[]
    for d in docs:
        summary,matches=inspect(d)
        details.append(summary)
        checks+=matches
    for r in range(3):
        for field in ('initial','seed'):
            assert len(set(v[field] for v in details if v['rep']==r))==1
    assert len({d['initial'] for d in details})==3
    assert len(checks)==3*sum(sum(d['candidates'].values()) for d in docs)
    ages=sorted({d['g'] for d in docs})
    gates=[]
    for g in ages:
        sliced=[d for d in details if d['g']==g]
        assert sorted(v['rep'] for v in sliced)==[0,1,2]
        for a in ARMS:
            for j,c in enumerate(COSTS):
                q=[v['groups'][a] for v in sliced]
                hits=[z['prices'][j]['confirmed'] for z in q]
                gates.append(dict(g=g,arm=a,cost=c,trials=sum(z['n'] for z in q),
                    late5=sum(z['late5'] for z in q),candidates=sum(z['candidates'] for z in q),
                    wins=sum(z['prices'][j]['screen_wins'] for z in q),
                    confirmed=sum(hits),families=sum(n>0 for n in hits),advance=sum(n>0 for n in hits)>=2))
    save('summary.json',dict(details=details,gates=gates,confirmation_rows=len(checks)))
    table('gates.csv',gates)
    table('confirmation.csv',checks)
    table('crowding.csv',crowd())
    print('ages',ages,'candidates',len(checks)//3,'gates passed',[q for q in gates if q['advance']])


if __name__=='__main__':
    main()
