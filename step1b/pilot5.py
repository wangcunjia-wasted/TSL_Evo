"""Pilot 5: paired symmetric competition after the coastal migration experiment."""
import hashlib
import json
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor
from pilot4 import (HERE, BANDS, torch, np, frozen, fingerprint, submit, w, clip,
                    atomic_text, load, save, Population, evaluate, metrics)
from p3_core import listen
from p4_controls import battery, same_background
from p5_pond import (ARMS, UNIT, N, BUDGET, Plays, actions, summary, select,
                     live, partition, payoff)
import p4_controls

END=240
INTERVAL=40
BASE=BANDS[3]


def stream_id(rep,use,g):
    if not (0<=rep<=2 and 0<=use<=9 and 0<=g<=END):
        raise ValueError('invalid experiment index')
    return 210000000+100000*rep+1000*use+g


def proposals(rep,g):
    gen=np.random.default_rng(stream_id(rep,1,g))
    sd=np.full(1089,.035,np.float32)
    sd[208]=.04
    sd[209:273]=.08
    raw=gen.standard_normal((8,3,1089)).astype('float32')*sd
    raw*=np.array([.3,1,2.5],np.float32)[None,:,None]
    return (np.stack([raw,-raw],axis=2).reshape(48,1089),
            np.random.default_rng(stream_id(rep,2,g)).permutation(8),
            np.random.default_rng(stream_id(rep,3,g)).permutation(56))


def collect(genes,s):
    rows,fire=evaluate(genes,s,True)
    a=actions(fire,s.releases)
    # Pilot 4 scalar ledger remains an independent integer check of every encounter.
    np.testing.assert_array_equal((a.before+a.after).sum(2),rows[:,:,3])
    np.testing.assert_array_equal(a.hit.sum(2),rows[:,:,4]+rows[:,:,5])
    for k in (0,1):
        np.testing.assert_array_equal((a.hit*(s.outcomes==k)).sum(2),rows[:,:,4+k])
    return a,rows


def real_per_seat(arm,a,rivals):
    if arm!='C1':
        return live(a,80 if arm=='C0' else BUDGET)[0]
    deaths=[]
    for i in range(N):
        x=Plays(*(np.concatenate([getattr(rivals,k),getattr(a,k)[i:i+1]])
                  for k in ('hit','before','after')))
        deaths.append(live(x)[0][-1])
    return np.array(deaths)


def next_gen(arm,old,s,rivals,plan,g):
    start=time.perf_counter()
    delta,order,keys=plan
    genes=np.vstack([old.genes,clip(np.repeat(old.genes,6,axis=0)+delta)])
    a,rows=collect(genes,s)
    idx,returns,final,change=select(arm,a,order,keys,rivals)
    kept=a.take(idx)
    deaths=real_per_seat(arm,kept,rivals)
    if arm=='C0':
        np.testing.assert_array_equal(deaths<0,rows[idx,:,1]<0)
        np.testing.assert_array_equal(final*10000,rows[idx,:,0]*UNIT)
    lineage=[]
    for i,slot in enumerate(idx):
        parent=old.lineage[i]
        if slot==i:
            lineage.append(parent)
        else:
            lineage.append(dict(id=f'{arm}/{g}/{slot}',founder=parent['founder'],
                                parent=parent['id'],birth=g))
    pop=Population(genes[idx].copy(),lineage)
    log=dict(line=lineage,selected=idx.tolist(),update_order=order.tolist(),
             gains=change.tolist(),net=float(final.mean()/(UNIT*s.outcomes.shape[1])),
             post_net=final.tolist(),live_deaths=deaths.tolist(),
             lived=int((deaths<0).sum()),frames=56*s.latent.numel()//24,
             hits_early=(kept.hit*(s.outcomes==0)).sum((1,2)).tolist(),
             hits_late=(kept.hit*(s.outcomes==1)).sum((1,2)).tolist(),
             seconds=time.perf_counter()-start)
    # Candidate-level fixed horizon settlement and raw solitary events, not live deaths.
    ledger=np.stack((returns,rows[:,:,3],rows[:,:,4],rows[:,:,5],rows[:,:,6]),axis=-1)
    return pop,log,ledger


def label_trial(m,y):
    c=m['clued']
    gap=np.subtract(c['gain'],m['swap']['gain'])/(10000*y.shape[1])
    single=np.maximum((y==0).sum(1),(y==1).sum(1))*8/y.shape[1]-1
    cnet=np.array(c['gain'])/(10000*y.shape[1])
    d=dict(mean=float(gap.mean()),wins=int((gap>0).sum()),
           ideal_single_mean=float(single.mean()),above_ideal=float((cnet-single).mean()))
    sound=c['net']>0 and c['survival']>=5 and c['false_open']<=.15
    paired=gap.mean()>=.30 and (gap>0).sum()>=7
    early=c['early']-m['swap']['early']>=.10
    late=c['late']-m['swap']['late']>=.10
    if c['opens']==0:
        role='silent'
    elif not sound:
        role='not_qualified'
    elif paired and early and late and min(c['early'],c['late'])>=.50:
        role='dual'
    elif paired and early and c['early']>=.40 and c['late']<.15:
        role='early'
    elif paired and late and c['late']>=.40 and c['early']<.15:
        role='late'
    else:
        role='mixed'
    d['late_capable']=bool(sound and paired and late and c['late']>=.40)
    return role,d


def population_response(arm,plays,labels,rivals):
    if arm=='C2':
        return summary(plays,labels)
    if arm=='C0':
        return summary(plays,labels,80)
    pools=[]
    for i in range(N):
        p=Plays(*(np.concatenate([getattr(rivals,k),getattr(plays,k)[i:i+1]])
                  for k in ('hit','before','after')))
        pools.append(summary(p,labels))
    return dict(focal_live=[x['live_seats'][7] for x in pools],
                focal_net=[x['ghost_seats'][7] for x in pools],separate_pools=pools)


def competition_swap(role,plays,outcomes):
    # Diagnostic only: replicate the first qualifying member of each specialty.
    if 'early' not in role or 'late' not in role:
        return None
    result={}
    for n in (1,4,7):
        ix=[role.index('late')]*n+[role.index('early')]*(N-n)
        mix=plays.take(ix)
        pay=partition(mix,np.arange(N))/(UNIT*outcomes.shape[1])
        result[n]=dict(late=float(pay[:n].mean()),early=float(pay[n:].mean()),
                       alive=int((live(mix)[0]<0).sum()))
    return result


def examine(base,pool,rep,g,state,founders,pause,confirm=False,lives=8,rounds=100):
    key=stream_id(rep,5 if confirm else 4,g)
    result={a:dict(seats=[{} for _ in range(N)]) for a in ARMS}
    for j,condition in enumerate(w.EXAMS):
        pause(.1)
        s=listen(base,submit(pool,key,lives,BASE,j,rounds),BASE)
        if not j:
            rivals=collect(founders[:7],s)[0]
            joint={}
            y=s.outcomes
        else:
            np.testing.assert_array_equal(s.outcomes,y)
        for arm,pop in state.items():
            a,rows=collect(pop.genes,s)
            for ix,row in enumerate(rows):
                result[arm]['seats'][ix][condition]=dict(**metrics(row,y),
                        gain=row[:,0].tolist(),deaths=row[:,1].tolist())
            if not j:
                joint[arm]=a
                result[arm]['pond']=population_response(arm,a,y,rivals)
            pause(.05)
    for arm,v in result.items():
        for i,m in enumerate(v['seats']):
            m['role'],m['paired']=label_trial(m,y)
            m['id']=state[arm].lineage[i]['id']
        v['best_late']=max(range(8),key=lambda i:v['seats'][i]['clued']['late'])
        v['best_net']=max(range(8),key=lambda i:v['seats'][i]['clued']['net'])
        if arm=='C2':
            v['inversion']=competition_swap([x['role'] for x in v['seats']],joint[arm],y)
    return dict(seed=key,groups=result,frames=(3*8*3+7)*lives*rounds*160)


def control_checks(base,path,rep,state,screen,confirm,pause):
    checks={}
    for arm in ARMS:
        for i,m in enumerate(screen['groups'][arm]['seats']):
            if not m['paired']['late_capable']:
                continue
            q=confirm['groups'][arm]['seats'][i]
            slot=f'{arm}_{i}'
            if not q['paired']['late_capable']:
                checks[slot]=dict(confirmed=False)
                continue
            pause(.2)
            gene=state[arm].genes[i:i+1]
            check=battery(base,gene,stream_id(rep,6,END))
            check['paired']=same_background(base,gene,stream_id(rep,7,END))
            check['confirmed']=True
            check['gap_ok']=bool(check['gap']['net']>0 and check['gap']['survival']>=5
                                and check['gap']['late']>=.40 and check['gap']['false_open']<=.15)
            checks[slot]=check
            atomic_text(path/'controls.json',checks)
    return checks


def audit(path,end,interval):
    totals={a:dict(frames=0,updates=0,first_late_active=None) for a in ARMS}
    hist=[]
    previous={}
    for g in range(1,end+1):
        with np.load(path/f'g{g:02d}.npz',allow_pickle=False) as f:
            d=json.loads(f['log'].item())
            group={}
            for a,r in d['records'].items():
                p=totals[a]
                p['frames']+=r['frames']
                p['updates']+=sum(t!=i for i,t in enumerate(r['selected']))
                if p['first_late_active'] is None and sum(r['hits_late'])>0:
                    p['first_late_active']=g
                ledger=f['counts_'+a]
                score=ledger[:,:,0].sum(1)
                for i,k in enumerate(r['selected']):
                    assert k==i or 8+6*i<=k<14+6*i
                    assert score[k]==max(score[i],max(score[8+6*i:14+6*i]))
                    assert (score[k]>score[i])==(k!=i)
                    assert score[k]-score[i]==r['gains'][i]
                    if g>1:
                        par=previous[a]['line'][i]
                        if k==i:
                            assert r['line'][i]==par
                        else:
                            assert r['line'][i]['parent']==par['id']
                group[a]=[r['net'],r['lived'],sum(r['hits_early']),sum(r['hits_late'])]
            previous=d['records']
            hist.append(dict(g=g,groups=group,seconds=d['seconds']))
    assert len({r['frames'] for r in totals.values()})==1
    tests={g:json.loads((path/f'exam_{g}.json').read_text()) for g in range(0,end+1,interval)}
    return dict(budget=totals,history=hist,exams=tests)


def run(rep,pause,smoke=False):
    end,interval,lives,rounds=(2,2,2,4) if smoke else (END,INTERVAL,4,100)
    path=HERE/'runs'/('pilot5_smoke' if smoke else f'pilot5_r{rep}')
    src=HERE/'runs'/f'pilot4_g240_r{rep}'
    pause(.1)
    base,_=frozen()
    old=json.loads((src/'config.json').read_text())
    assert old['rep']==rep and old['frozen']==fingerprint(base) and old['finish']==256
    oldpop=load(src,256)[0]['elite_B3_stop']
    founders=oldpop.genes.copy()
    state={a:Population(founders.copy(),[dict(id=m['id'],founder=m['id'],parent=None,birth=0)
                                       for m in oldpop.lineage]) for a in ARMS}
    files=['pilot5.py','p5_pond.py','p4_controls.py','pilot4.py','p4_gru.py','p3_core.py',
           'pilot3.py','pilot2.py','probe.py']
    cfg=dict(rep=rep,base=old['frozen'],founders=oldpop.lineage,end=end,interval=interval,
             cap=BUDGET,rounds=rounds,train_lives=lives,smoke=smoke,
             founder_digest=hashlib.sha256(founders.tobytes()).hexdigest(),
             files={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in files})
    path.mkdir(exist_ok=True)
    config=path/'config.json'
    if config.exists():
        if cfg!=json.loads(config.read_text()):
            raise ValueError('incompatible checkpoint')
    else:
        atomic_text(config,cfg)
    p4_controls.ThreadPoolExecutor=lambda count: ThreadPoolExecutor(1)
    def check(g,pool):
        file=path/f'exam_{g}.json'
        if not file.exists():
            doc=examine(base,pool,rep,g,state,founders,pause,lives=2 if smoke else 8,rounds=rounds)
            atomic_text(file,doc)
            print('exam',g,{a:[q['role'] for q in r['seats']] for a,r in doc['groups'].items()},flush=True)
    with ThreadPoolExecutor(1) as pool:
        check(0,pool)
        first=1
        while (path/f'g{first:02d}.npz').exists():
            first+=1
        if first>1:
            state,_=load(path,first-1)
            if (first-1)%interval==0:
                check(first-1,pool)
        for gen in range(first,end+1):
            pause(.25)
            t=time.perf_counter()
            sound=listen(base,submit(pool,stream_id(rep,0,gen),lives,BASE,0,rounds),BASE)
            audio=time.perf_counter()-t
            rivals=collect(founders[:7],sound)[0]
            plan=proposals(rep,gen)
            nxt,logs,ledger={},{},{}
            for arm in ARMS:
                pause(.12)
                nxt[arm],logs[arm],ledger[arm]=next_gen(arm,state[arm],sound,rivals,plan,gen)
            save(path,gen,nxt,logs,ledger,time.perf_counter()-t,audio)
            state=nxt
            if gen%10==0 or smoke:
                print('gen',gen,[round(logs[a]['net'],4) for a in ARMS],flush=True)
            if gen%interval==0:
                check(gen,pool)
        report=audit(path,end,interval)
        confirm=examine(base,pool,rep,end,state,founders,pause,True,lives=2 if smoke else 8,rounds=rounds)
        report['confirmation']=confirm
        report['controls']=control_checks(base,path,rep,state,report['exams'][end],confirm,pause)
        atomic_text(path/'pilot5_results.json',report)

