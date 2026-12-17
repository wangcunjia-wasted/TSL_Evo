"""Frozen checkpoint replay. All examinations use separate development streams."""
import json
import time
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from p6b_evolve import (ROOT,HERE,RES,POINTS,seed,metadata,frozen,torch,BANDS,w,load,
                        atomic_text,submit,file_hash)
from p6b_probe import panel,diagnose
from p6_physics import net,replay,UNIT
from p3_core import listen,accounts,metrics
from pilot4 import evaluate
from pilot5 import label_trial
import p4_controls as controls


def pond(t,y,energy):
    k=t.hit.sum(0)
    final=net(t,k-t.hit,2.,energy)
    deaths=replay(t,[2.],energy)[0,0]
    q=dict(energy=energy,net=float(final.mean()/(UNIT*y.shape[1])),
           net_seats=(final.mean(1)/(UNIT*y.shape[1])).tolist(),
           deaths=deaths.tolist(),alive=int((deaths<0).sum()),by_life=(deaths<0).sum(0).tolist(),
           by_seat=(deaths<0).sum(1).tolist(),extinct=int((deaths>=0).all(0).sum()))
    # Death before release can occur within a round, so count live recipients explicitly.
    cash=np.full((8,len(y)),20*UNIT,np.int64)
    received=np.zeros_like(k)
    paid=np.zeros_like(k)
    for j in range(y.shape[1]):
        cash-=UNIT+2*UNIT*t.pre[:,:,j].astype(np.int64)
        who=(cash>0)&(t.hit[:,:,j]>0)
        n=who.sum(0)
        share=np.minimum(10*UNIT,energy*UNIT//np.maximum(n,1))
        cash+=who*share
        cash-=2*UNIT*t.post[:,:,j].astype(np.int64)
        received[:,j]=n
        paid[:,j]=n*share
        assert (paid[:,j]<=energy*UNIT).all()
        np.testing.assert_array_equal(cash>0,(deaths<0)|(deaths>j+1))
    for i,lab in enumerate(['early','late']):
        count=received[y==i]
        q[lab]=dict(events=len(count),unclaimed=int((count==0).sum()),
                   histogram=np.bincount(count,minlength=9).tolist(),
                   unused=float(len(count)*energy-paid[y==i].sum()/UNIT))
    return q


def exchange(roles,t,y,energy):
    if not ('early' in roles and 'late' in roles):
        return None
    out={}
    for n in (1,4,7):
        ix=[roles.index('late')]*n+[roles.index('early')]*(8-n)
        mix=t.take(ix)
        d=pond(mix,y,energy)
        out[str(n)]=dict(late=float(np.mean(d['net_seats'][:n])),
                         early=float(np.mean(d['net_seats'][n:])),alive=d['alive'])
    return out


def score_row(row,y):
    return dict(**metrics(row,y),gain=row[:,0].tolist(),death=row[:,1].tolist())


def checks(m,rounds):
    c=m['clued']
    m['survives']=c['net']>0 and c['survival']>=5
    for k in ('swap','indep'):
        d=np.subtract(c['gain'],m[k]['gain'])/(10000*rounds)
        m['vs_'+k]=dict(gap=float(d.mean()),wins=int((d>0).sum()),
                  passed=bool(d.mean()>=.30 and (d>0).sum()>=7))
    m['qualified']=bool(m['survives'] and (m['vs_swap']['passed'] or m['vs_indep']['passed']))


def pick_local(pop,rank,fork):
    return next((i for i in rank if pop.lineage[i]['arrival'] and pop.lineage[i]['local_birth']>fork),None)


@torch.inference_mode()
def exam(base,pool,path,cfg,g,confirm=False):
    rep=cfg['rep']
    key=seed(rep,9 if confirm else 8,3,g)
    state,log=load(path,g)
    groups={k:p for k,p in state.items() if k[1]=='3'}
    lives,rounds=(2,6) if cfg['smoke'] else (8,100)
    start=time.perf_counter()
    q=panel(base,pool,key,lives,rounds)
    y=q.sound.outcomes
    output={}
    for lab,pop in groups.items():
        rank=log['records'][lab]['rank']
        local=pick_local(pop,rank,cfg['fork']) if lab.endswith('stop') else None
        info=output[lab]=dict(rank=rank,local=local,seats=[])
        probe,req,t=diagnose(pop.genes,q)
        raw=accounts(req,y,q.sound.releases,3840,8640,20000,160,640,9600)
        np.testing.assert_array_equal(t.hit.sum(2),raw[:,:,4]+raw[:,:,5])
        np.testing.assert_array_equal(net(t,t.hit.sum(0)-t.hit,2.,80)*10000,raw[:,:,0]*UNIT)
        np.testing.assert_array_equal(replay(t,[2.],80)[0,0]<0,raw[:,:,1]<0)
        for i,row in enumerate(raw):
            info['seats'].append(dict(line=pop.lineage[i],clued=score_row(row,y),probe=probe[i]))
        info['pond']=pond(t,y,RES[lab[0]][3])
        info['_t']=t
        time.sleep(.05)
    for j,test in enumerate(w.EXAMS[1:],1):
        s=listen(base,submit(pool,key,lives,BANDS[3],j,rounds),BANDS[3])
        np.testing.assert_array_equal(s.outcomes,y)
        np.testing.assert_array_equal(s.releases,q.sound.releases)
        for lab,pop in groups.items():
            rows=evaluate(pop.genes,s)
            for i,row in enumerate(rows):
                output[lab]['seats'][i][test]=score_row(row,y)
            time.sleep(.04)
    for lab,info in output.items():
        for m in info['seats']:
            m['role'],m['paired']=label_trial(m,y)
            checks(m,rounds)
        roles=[m['role'] for m in info['seats']]
        info['exchange']=exchange(roles,info.pop('_t'),y,RES[lab[0]][3])
        info['best_late']=max(info['rank'],key=lambda i:info['seats'][i]['clued']['late'])
        info['best_net']=max(info['rank'],key=lambda i:info['seats'][i]['clued']['net'])
    return dict(rep=rep,g=g,seed=key,confirm=confirm,groups=output,seconds=time.perf_counter()-start,
                ordering=['target','empty_cue','no_tone'],source=file_hash(path/f'g{g:02d}.npz'))


def targets(screen,confirm):
    jobs=[]
    for lab,x in screen['groups'].items():
        q=confirm['groups'][lab]
        assert q['local']==x['local']
        for i,(old,new) in enumerate(zip(x['seats'],q['seats'])):
            assert old['line']==new['line']
            local=x['local']==i and old['qualified']
            late=old['paired']['late_capable'] and new['paired']['late_capable']
            if local or late:
                jobs.append((lab,i,local,late))
    return jobs


def intervene(base,path,cfg,screen,confirm):
    rep=cfg['rep']
    state,_=load(path,cfg['finish'])
    out={}
    controls.ThreadPoolExecutor=lambda count: ThreadPoolExecutor(2)
    for lab,i,local,late in targets(screen,confirm):
        token=f'{lab}_{i}'
        target=path/f'control_{token}.json'
        if target.exists():
            out[token]=json.loads(target.read_text())
            continue
        x=state[lab].genes[i:i+1]
        block=controls.battery(base,x,seed(rep,10,3,256))
        block['paired']=controls.same_background(base,x,seed(rep,11,3,256))
        gap=block['gap']
        block.update(local=local,late=late,slot=i,group=lab)
        block['normal_checks']=bool(gap['net']>0 and gap['survival']>=5 and
                 block['sham']['changed_actions']==0 and block['paired']['all']['max_score_gap']<1e-5 and
                 block['paired']['all']['action_disagreements']==0)
        block['late_checks']=bool(block['normal_checks'] and gap['late']>=.40 and gap['false_open']<=.15)
        atomic_text(target,block)
        out[token]=block
        print('intervention',rep,token,block['normal_checks'],block['late_checks'],flush=True)
        time.sleep(.2)
    return out


def run(base,rep,smoke=False):
    path=ROOT/('smoke' if smoke else f'r{rep}')
    cfg=json.loads((path/'config.json').read_text())
    assert metadata(base,rep,smoke)==cfg
    files=['p6b_exams.py','p6b_probe.py','pilot5.py','p4_controls.py']
    hashes={n:file_hash(HERE/n) for n in files}
    lock=path/'diagnostic_config.json'
    if lock.exists():
        assert json.loads(lock.read_text())==hashes
    else:
        atomic_text(lock,hashes)
    points=(4,8) if smoke else POINTS
    with ThreadPoolExecutor(2) as pool:
        for g in points:
            target=path/f'exam_{g}.json'
            if not target.exists():
                doc=exam(base,pool,path,cfg,g)
                atomic_text(target,doc)
                print('exam',rep,g,round(doc['seconds'],2),
                      {k:round(max(v['clued']['late'] for v in d['seats']),3)
                       for k,d in doc['groups'].items()},flush=True)
        screen=json.loads(target.read_text())
        new=path/'confirmation.json'
        if not new.exists():
            atomic_text(new,exam(base,pool,path,cfg,points[-1],True))
        confirm=json.loads(new.read_text())
    block=intervene(base,path,cfg,screen,confirm) if not smoke else {}
    atomic_text(path/'controls.json',block)
    print('diagnostics done',rep,len(block),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--reps',type=int,nargs='+',default=[0,1,2],choices=[0,1,2])
    args=ap.parse_args()
    base,_=frozen()
    for r in ([0] if args.smoke else args.reps):
        run(base,r,args.smoke)
