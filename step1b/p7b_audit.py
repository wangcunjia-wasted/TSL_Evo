"""Offline verification of population updates, developmental tests and predeclared gates."""
import argparse, hashlib, json
from collections import Counter
from pathlib import Path
from statistics import mean
import numpy as np
import p7b_evolve as e
from p7b_world import ARMS,PRIOR,RES,BANDS,seed
from p7b_exams import KINDS, TARGET, read, resident, behavior, passed, candidates
from p6b_audit import csvout
from p6_physics import UNIT
from p7b_evolve import ROOT,POINTS,atomic_text,file_hash

def audit(r):
    path=ROOT/f'r{r}'
    cfg=read(path/'config.json')
    assert cfg['rep']==r and cfg['fork']==240 and cfg['finish']==256 and not cfg['smoke']
    assert cfg['lives']==4 and cfg['rounds']==100
    for f,h in cfg['files'].items():
        loc=Path(e.prev.w.__file__) if f==Path(e.prev.w.__file__).name else e.HERE/f
        assert file_hash(loc)==h
    history=[];ancestry={};totals=Counter();old={};last={}
    for g in range(257):
        with np.load(path/f'g{g:02d}.npz',allow_pickle=False) as data:
            rec=json.loads(data['log'].item())['records']
            assert len(rec)==(12 if g<=240 else 15)
            state={}
            for z in range(4):
                assert len({rec[a+'_B'+str(z)]['events'][2] for a in ARMS})==1
                for a,arm in enumerate(ARMS):
                    plan=e.schedule(r,z,g,a)
                    _,order,ties,_,rankkey=plan
                    for k,origin,mig in e.plan_groups(a,z,g,240):
                        v=rec[k]
                        n=56 if g else 8
                        assert v['energy']==RES[z] and v['stream']==seed(r,1,z,g)
                        assert v['order']==order.tolist() and sum(v['events'])==400
                        assert v['frames']==n*64000
                        totals[arm]+=v['frames']
                        src=None
                        if mig:
                            upstream=arm+'_B'+str(z-1)
                            src=old[upstream],last[upstream]['rank']
                        if g:
                            x,inc=e.make_pool(old[origin],plan,src)
                        else:
                            x=data[k];inc={}
                            assert not x[:,209:273].any()
                            np.testing.assert_array_equal(x,e.chrono(x,e.rng(r,2,z,0,a))[0])
                        assert {str(j):t for j,t in inc.items()}==v['incoming']
                        assert len(inc)==4*int(mig)
                        assert hashlib.sha256(x.tobytes()).hexdigest()==v['hash']
                        ledger=data['counts_'+k]
                        assert ledger.shape==(n,4,5)
                        assert np.all(ledger[:,:,0]<=10*UNIT*ledger[:,:,2:4].sum(2)-round(BANDS[z].cost*UNIT)*ledger[:,:,1]-100*UNIT)
                        pay=ledger[:,:,0].sum(1)
                        sel=np.asarray(v['selected'])
                        for i,j in enumerate(sel):
                            choices=[i]+(list(range(8+6*i,14+6*i)) if g else [])
                            assert j==max(choices,key=lambda u:(pay[u],u==i,-ties[u]))
                            assert pay[j]-pay[i]==v['gains'][i]
                        pop=e.finish(k,g,x,old.get(origin),inc,sel)
                        for m in pop.lineage:
                            if m['id'] not in ancestry:
                                parent=m['parent']
                                m['founder']=ancestry[parent]['founder'] if parent else m['id']
                                ancestry[m['id']]=m
                            assert ancestry[m['id']]==m and m['founder'].startswith(arm+'_B')
                        assert pop.lineage==v['line']
                        founders=Counter(m['founder'] for m in pop.lineage)
                        assert len(founders)==v['founder_count'] and max(founders.values())/8==v['largest']
                        np.testing.assert_array_equal(data[k],pop.genes)
                        state[k]=pop
                        final=np.array(v['pay'])
                        assert np.lexsort((rankkey,-final.sum(1))).tolist()==v['rank']
                        assert abs(final.mean()/(UNIT*100)-v['net'])<1e-10
                        assert (np.array(v['death'])<0).sum()==v['alive']
                        assert ledger[sel,:,2:4].sum((0,1)).tolist()==v['hits']
                        history.append(dict(rep=r,g=g,group=k,arm=arm,zone=z,stop=k.endswith('_stop'),
                            founder_count=len(founders),largest=v['largest'],founders=json.dumps(founders),
                            updates=int(sum(i!=j for i,j in enumerate(sel))),incoming=len(inc),
                            migrated=sum(j in inc for j in sel),frames=v['frames'],net=v['net'],alive=v['alive'],
                            best=final.sum(1).max()/(400*UNIT),early=v['hits'][0],late=v['hits'][1],
                            early_n=v['events'][0],late_n=v['events'][1],empty_n=v['events'][2]))
            if not g:assert len({v['hash'] for v in rec.values()})==12
            old=state;last=rec
    assert set(totals.values())=={(4*8+56*(256*4+16))*64000}
    chains={}
    for k,p in old.items():
        if '_B3' not in k:continue
        chains[k]=[]
        for m in p.lineage:
            seq=[];first=m['founder']
            while m:
                seq.append(m['id'])
                m=ancestry[m['parent']] if m['parent'] else None
            assert seq[-1]==first
            chains[k].append(seq[::-1])
    csvout(path/'history.csv',history)
    atomic_text(path/'chains.json',chains)
    atomic_text(path/'audit.json',dict(snapshots=257,totals=dict(totals),history_rows=len(history)))
    print('audit',r,len(history),totals,flush=True)

def seat_row(r,k,t,test,info,i):
    m=info['seats'][i];q=m['clued'];line=m['line'];p=m['probe']
    assert len(p['z'])==8 and p['max_error']<2e-4
    row=dict(rep=r,group=k,exam=t,site=test,slot=i+1,rank=info['rank'].index(i)+1,
             lineage=line['id'],founder=line['founder'],arrival=line['arrival'],birth=line['local_birth'],
             resident=resident(m,240),representative=info['representative']==i,role=m['role'],
             qualified=m['qualified'],net=q['net'],alive=q['survival'],early=q['early'],late=q['late'],
             false_open=q['false_open'],opens=q['opens'],swap=m['swap']['net'],indep=m['indep']['net'],
             pond_net=info['pond']['net_seats'][i],pond_alive=info['pond']['by_seat'][i],
             zmax=max(p['z']),probe_error=p['max_error'])
    for u,z in enumerate(p['z']):row['z'+str(u+1)]=z
    for lab in ['swap','indep']:
        gap=np.subtract(q['gain'],m[lab]['gain'])/1000000
        assert abs(m['vs_'+lab]['gap']-gap.mean())<1e-10
        assert m['vs_'+lab]['wins']==int((gap>0).sum())
        row[lab+'_gap']=float(gap.mean());row[lab+'_wins']=int((gap>0).sum())
    for j,kind in enumerate(KINDS):
        u=p[kind];n=u['events']
        assert n==info['panel']['counts'][0][j]
        assert abs(u['hits'][0]/n-q[kind])<1e-10
        row[kind+'_events']=n
        row[kind+'_drop']=m['drop'][kind]
        row[kind+'_behavior']=behavior(m,kind)
        row[kind+'_swap']=m['swap'][kind]
        row[kind+'_indep']=m['indep'][kind]
        for b,c in enumerate(['target','empty','none']):
            assert u['hits'][b]+u['cooldown'][b]==u['requests'][b]
            for f in ['hits','cooldown','requests']:row[kind+'_'+f+'_'+c]=u[f][b]
            row[kind+'_score_'+c]=u['mean'][b]
            if b:
                row[kind+'_vs_'+c]=u['diff'][b-1]
                row[kind+'_above_'+c]=u['above'][b-1]
    return row

def decide(rows,block,kind):
    m=rows['local'][0]
    ids=[q for pair in rows.values() for q in pair]
    assert all(x['line']==m['line'] for x in ids)
    out=dict(resident=resident(m,240))
    for test,l in rows.items():
        for index,x in enumerate(l):
            target=behavior(x,kind) and x['drop'][kind]>=.10 and x['vs_swap']['passed']
            assert target==(x['role']==kind)
            out[test+str(index)]=target
        out[test+'_behavior']=all(behavior(x,kind) for x in l)
        out[test+'_role']=all(x['role']==kind for x in l)
    out['paired_roles']=out['local_role'] and out['coast_role']
    out['coast_identity']=all(x['drop'][kind]>=.10 and x['vs_swap']['passed'] for x in rows['coast'])
    out['intervention']=block is not None
    out['controls_ok']=bool(block and all(passed(block,t,kind) for t in rows))
    if out['resident'] and out['paired_roles']:assert block
    out['pass_gate']=out['resident'] and out['paired_roles'] and out['controls_ok']
    return out

def summarize(r,seats,checks):
    path=ROOT/f'r{r}'
    for f,h in read(path/'exam_config.json').items():assert file_hash(e.HERE/f)==h
    for t in [*POINTS,'confirm']:
        new=t=='confirm';g=256 if new else t
        doc=read(path/f'exam_{t}.json')
        assert doc['rep']==r and doc['g']==g and doc['confirm']==new
        assert doc['source']==file_hash(path/f'g{g:02d}.npz')
        log=e.load(path,g,True)['records']
        assert len(doc['groups'])==(6 if g==256 else 3)
        for k,ex in doc['groups'].items():
            arm=k.split('_')[0]
            for site,info in ex.items():
                assert len(info['seats'])==8 and info['rank']==log[k]['rank']
                assert [x['line'] for x in info['seats']]==log[k]['line']
                assert info['panel']['prior']==list(PRIOR[arm if site=='local' else 'Coast'])
                assert info['panel']['seed']==seed(r,(8 if site=='local' else 10)+int(new),3,g)
                p=info['pond']
                assert sum(p['by_seat'])==p['alive']==sum(p['by_life']) and p['energy']==36
                for i in range(8):seats.append(seat_row(r,k,t,site,info,i))
        if t==256:screen=doc
    blocks=read(path/'controls.json')
    assert set(blocks)=={f'{k}_{i+1}' for k,i,_ in candidates(screen,doc)}
    out={}
    for k,info in doc['groups'].items():
        arm=k.split('_')[0];stop=k.endswith('_stop')
        roles={t:[m['role'] for m in v['seats']] for t,v in info.items()}
        accepted={kind:[] for kind in KINDS}
        for i in range(8):
            rows={t:[d['groups'][k][t]['seats'][i] for d in (screen,doc)] for t in ('local','coast')}
            block=blocks.get(f'{k}_{i+1}')
            if block:assert block['line']==rows['coast'][0]['line']
            for kind in KINDS:
                flags=decide(rows,block,kind)
                if flags['pass_gate'] and stop:accepted[kind].append(i+1)
                checks.append(dict(rep=r,group=k,slot=i+1,kind=kind,**flags,
                                   eligible_branch=stop,target=kind==TARGET.get(arm)))
        out[k]=dict(roles=roles,accepted=accepted,
                    ponds={t:v['pond'] for t,v in info.items()},
                    inversion={t:v['exchange'] for t,v in info.items()})
    return out

def reduce_all():
    seats=[];checks=[]
    res=[summarize(r,seats,checks) for r in range(3)]
    assert len(seats)==3*2*8*(7*3+2*6)
    assert len(checks)==3*6*8*2
    passed_reps={a:[r for r,d in enumerate(res) if d[a+'_B3_stop']['accepted'][kind]] for a,kind in TARGET.items()}
    csvout(ROOT/'seats.csv',seats)
    csvout(ROOT/'gates.csv',checks)
    atomic_text(ROOT/'summary.json',dict(repeats=res,passed_reps=passed_reps,
        qualified_for_merge=all(len(rr)>=2 for rr in passed_reps.values()),seat_panels=len(seats)))
    print('reduced',len(seats),passed_reps)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train-only',type=int,choices=range(3))
    p.add_argument('--reduce-only',action='store_true')
    opt=p.parse_args()
    if opt.train_only is not None:audit(opt.train_only)
    else:
        if not opt.reduce_only:
            for r in range(3):audit(r)
        reduce_all()
