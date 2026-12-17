"""Offline validation and reduction of saved Pilot 6B snapshots and diagnostic panels."""
import json
import hashlib
import csv
from pathlib import Path
import numpy as np
import p6b_evolve as e
from p6b_evolve import ROOT,RES,POINTS,UNIT,load,seed,schedule,atomic_text


def read(f):
    return json.loads(f.read_text(encoding='utf8'))


def csvout(file,rows):
    with file.open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def audit(rep):
    folder=ROOT/f'r{rep}'
    cfg=read(folder/'config.json')
    assert cfg['rep']==rep and cfg['finish']==256 and not cfg['smoke']
    assert cfg['rounds']==100 and cfg['lives']==4
    prev={}
    stats={}; history=[]; ancestry={}
    for g in range(257):
        path=folder/f'g{g:02d}.npz'
        with np.load(path,allow_pickle=False) as f:
            log=json.loads(f['log'].item())
            rec=log['records']
            assert len(rec)==(16 if g<=240 else 20)
            plans=[schedule(rep,z,g) for z in range(4)]
            state={}
            for k,d in rec.items():
                a=k[0];z=int(k[1]);stop=k.endswith('_stop')
                energy=RES[a][z]
                assert d['energy']==energy and d['stream']==seed(rep,1,z,g)
                count=f['counts_'+k]
                n=56 if g else 8
                assert count.shape==(n,4,5) and d['frames']==n*64000
                plan=plans[z];_,order,ties,sockets,rankkey=plan
                assert order.tolist()==d['order']
                assert len(d['incoming'])==(4 if z and g and g%4==0 and not stop else 0)
                old=k[:2] if stop and g==241 else k
                if g:
                    src=None
                    if d['incoming']:
                        origin=a+str(z-1)
                        src=prev[origin],last[origin]['rank']
                    raw,donors=e.make_pool(prev[old],plan,src)
                    assert {str(j):t for j,t in donors.items()}==d['incoming']
                else:
                    raw=f[k];donors={}
                    assert not raw[:,209:273].any()
                    if a!='D':
                        multi,tau=e.chrono(f['D'+str(z)],e.noise(rep,2,z,0))
                        np.testing.assert_array_equal(raw,multi)
                assert hashlib.sha256(raw.tobytes()).hexdigest()==d['hash']
                pay=count[:,:,0].sum(1)
                idx=np.asarray(d['selected'])
                for i,j in enumerate(idx):
                    ids=[i]+(list(range(8+6*i,14+6*i)) if g else [])
                    best=max(ids,key=lambda m:(pay[m],m==i,-ties[m]))
                    assert j==best and pay[j]-pay[i]==d['gains'][i]
                t=e.finish(k,g,raw,prev.get(old),donors,idx)
                assert t.lineage==d['line']
                np.testing.assert_array_equal(f[k],t.genes)
                for m in d['line']:
                    if m['id'] in ancestry:
                        assert m==ancestry[m['id']]
                    ancestry[m['id']]=m
                state[k]=t
                solo=10*UNIT*count[:,:,2:4].sum(2)-round(UNIT*e.BANDS[z].cost)*count[:,:,1]-100*UNIT
                assert np.all(count[:,:,0]<=solo)
                if energy==80:
                    np.testing.assert_array_equal(count[:,:,0],solo)
                final=np.asarray(d['pay'])
                assert np.lexsort((rankkey,-final.sum(1))).tolist()==d['rank']
                assert abs(final.mean()/(UNIT*100)-d['net'])<1e-10
                assert (np.array(d['death'])<0).sum()==d['alive']
                assert count[idx,:,2:4].sum((0,1)).tolist()==d['hits']
                u=stats.setdefault(k,dict(frames=0,updates=0,incoming=0,migrated=0,first_positive=None,
                                        first_late=None,first_champion_positive=None))
                u['frames']+=d['frames']
                u['updates']+=int((idx!=np.arange(8)).sum())
                u['incoming']+=len(donors)
                u['migrated']+=sum(j in donors for j in idx)
                if u['first_positive'] is None and d['net']>0: u['first_positive']=g
                if u['first_late'] is None and d['hits'][1]>0: u['first_late']=g
                if u['first_champion_positive'] is None and final.sum(1).max()>0: u['first_champion_positive']=g
                history.append(dict(rep=rep,g=g,group=k,cost=e.BANDS[z].cost,energy=energy,
                     mean=d['net'],champion=float(final.sum(1).max()/(UNIT*400)),alive=d['alive'],
                     early=d['hits'][0],late=d['hits'][1],
                     updates=int((idx!=np.arange(8)).sum()),migrated=int(sum(j in donors for j in idx))))
            last=rec
            prev=state
    total=[sum(v['frames'] for k,v in stats.items() if k.startswith(a)) for a in RES]
    assert len(set(total))==1 and total[0]==(4*8+56*(256*4+16))*64000
    chains={}
    for k,p in prev.items():
        if k[1]!='3':continue
        chains[k]=[]
        for m in p.lineage:
            seq=[]
            while m:
                seq.append(m['id'])
                m=ancestry[m['parent']] if m['parent'] else None
            chains[k].append(seq[::-1])
    atomic_text(folder/'chains.json',chains)
    atomic_text(folder/'audit.json',dict(groups=stats,frames_per_arm=total[0],snapshots=257))
    csvout(folder/'history.csv',history)
    return stats


def reduce_exam(doc,summary):
    rep=doc['rep']; g=doc['g']; confirm=doc['confirm']
    path=ROOT/f'r{rep}'
    assert doc['seed']==seed(rep,9 if confirm else 8,3,g)
    assert doc['source']==e.file_hash(path/f'g{g:02d}.npz')
    records=load(path,g,True)['records']
    assert len(doc['groups'])==(8 if g==256 else 4)
    tag='confirm' if confirm else str(g)
    for k,x in doc['groups'].items():
        v=x['seats']; p=x['pond']; n=len(v)
        assert n==8 and x['rank']==records[k]['rank']
        assert [t['line'] for t in v]==records[k]['line']
        assert sum(p['by_life'])==p['alive']==sum(p['by_seat'])
        assert p['energy']==RES[k[0]][3]
        for i,t in enumerate(v):
            c=t['clued']
            probe=t['probe']
            assert probe['max_error']<2e-4 and len(probe['z'])==8
            row=dict(rep=rep,group=k,exam=tag,slot=i+1,rank=x['rank'].index(i)+1,
                     local_rep=i==x['local'],id=t['line']['id'],arrival=t['line']['arrival'],
                     birth=t['line']['local_birth'],role=t['role'],eligible=t['qualified'],
                     late_capable=t['paired']['late_capable'],net=c['net'],survival=c['survival'],
                     early=c['early'],late=c['late'],false_open=c['false_open'],
                     swap=t['swap']['net'],indep=t['indep']['net'],swap_wins=t['vs_swap']['wins'],
                     indep_wins=t['vs_indep']['wins'],above_ideal=t['paired']['above_ideal'],
                     pond_net=p['net_seats'][i],pond_alive=p['by_seat'][i],max_z=max(probe['z']))
            for j,z in enumerate(probe['z']):
                row['z'+str(j+1)]=z
            for lab in ('early','late'):
                z=probe[lab]
                assert abs(c[lab]-z['hits'][0]/z['events'])<1e-9
                row[lab+'_events']=z['events']
                for j,condition in enumerate(('target','empty','none')):
                    row[lab+'_score_'+condition]=z['mean'][j]
                    for field in ('requests','hits','cooldown'):
                        row[lab+'_'+field+'_'+condition]=z[field][j]/z['events']
                    assert z['cooldown'][j]+z['hits'][j]==z['requests'][j]
                    if j:
                        row[lab+'_vs_'+condition]=z['diff'][j-1]
                        row[lab+'_above_'+condition]=z['above'][j-1]/z['events']
            summary.append(row)


def final(rep,seats):
    folder=ROOT/f'r{rep}'
    for g in POINTS:
        d=read(folder/f'exam_{g}.json')
        reduce_exam(d,seats)
    confirm=read(folder/'confirmation.json')
    reduce_exam(confirm,seats)
    controls=read(folder/'controls.json')
    out={}
    for k,x in d['groups'].items():
        q=confirm['groups'][k]
        local=x['local']
        validated=[];dual=[];late_local=[];qualified=[]
        for i,(m,new) in enumerate(zip(x['seats'],q['seats'])):
            assert m['line']==new['line']
            ctrl=controls.get(f'{k}_{i}')
            if m['qualified'] and new['qualified']:qualified.append(i+1)
            if m['paired']['late_capable'] and new['paired']['late_capable']:
                assert ctrl and ctrl['late']
                if ctrl['late_checks']:
                    validated.append(i+1)
                    if m['role']==new['role']=='dual':dual.append(i+1)
                    if m['line']['arrival'] and m['line']['local_birth']>240:
                        late_local.append(i+1)
        info=None
        if local is not None:
            m=x['seats'][local]; new=q['seats'][local]
            ctrl=controls.get(f'{k}_{local}')
            if m['qualified']: assert ctrl and ctrl['local']
            info=dict(slot=local+1,id=m['line']['id'],arrival=m['line']['arrival'],
                      birth=m['line']['local_birth'],net=m['clued']['net'],alive=m['clued']['survival'],
                      early=m['clued']['early'],late=m['clued']['late'],confirm_net=new['clued']['net'],
                      confirm_alive=new['clued']['survival'],screen=m['qualified'],confirmed=new['qualified'],
                      passed=bool(m['qualified'] and ctrl and ctrl['normal_checks']),
                      replicated=bool(m['qualified'] and new['qualified'] and ctrl and ctrl['normal_checks']))
        def brief(t):
            return dict(roles=[v['role'] for v in t['seats']],solo_alive=sum(v['clued']['survival'] for v in t['seats']),
                 mean=float(np.mean([v['clued']['net'] for v in t['seats']])),
                 mean_early=float(np.mean([v['clued']['early'] for v in t['seats']])),
                 max_late=max(v['clued']['late'] for v in t['seats']),
                 pond=t['pond'],inversion=t['exchange'],best_late=t['best_late']+1,best_net=t['best_net']+1)
        out[k]=dict(local=info,late_ok=validated,dual=dual,late_local=late_local,qualified=qualified,
                    initial=brief(x),confirmed=brief(q))
    return out


def main():
    seats=[]; results=[]
    for rep in range(3):
        stats=audit(rep)
        res=final(rep,seats)
        results.append(dict(rep=rep,train=stats,groups=res))
    assert len(seats)==3*8*(7*4+2*8)
    csvout(ROOT/'seats.csv',seats)
    atomic_text(ROOT/'summary.json',results)
    print('finished',len(seats),'seat examinations')
    for r in results:
        for k,x in r['groups'].items():
            print(r['rep'],k,'local',x['local'],'late',x['late_ok'],'dual',x['dual'])


if __name__=='__main__':
    main()
