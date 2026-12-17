"""Read-only local and original-coast examinations of the 7B-1 checkpoints."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import time
import numpy as np
import p4_controls as cuts
from p6b_probe import Panel,WIDTH,diagnose
from p6b_exams import pond,checks,score_row,exchange,pick_local
from p6_physics import UNIT,replay,net
from p3_core import accounts,metrics
from pilot4 import torch,w,Sound,encode,evaluate,BANDS
from pilot5 import label_trial
from p7b_world import ARMS,PRIOR,RES,seed,scene
from p7b_evolve import (atomic_text,file_hash,frozen,ROOT,POINTS,load,metadata,HERE)

TARGET={'West':'late','East':'early'}
KINDS=('early','late')
def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def exam_life(key,l,rounds,arm):
    gain,hist=w.calibration(key,l)
    raw=np.empty((3,rounds*160,34),np.float32)
    events=[];alt=[]
    for j in range(rounds):
        sc=scene(key,l,j,arm)
        cache={}
        for c in set(sc.identities):
            wave=w.render(sc,c)
            cache[c]=w.hear(wave,gain,hist)
            assert np.array_equal(wave[-2*w.HOP:],sc.noise[-2*w.HOP:])
        for t,c in enumerate(sc.identities):
            raw[t,160*j:160*(j+1)]=cache[c]
        if sc.outcome!=2:
            if 2 not in cache:cache[2]=w.hear(w.render(sc,2),gain,hist)
            alt.append(np.stack([cache[sc.outcome][:WIDTH],cache[2][:WIDTH],w.hear(sc.noise,gain,hist)[:WIDTH]]))
        events.append((sc.outcome,sc.release or -1,sc.onset,*sc.identities[1:]))
        hist=sc.noise[-2*w.HOP:].copy()
    return raw,alt,np.asarray(events)

@torch.inference_mode()
def build(base,pool,key,arm,lives=8,rounds=100):
    assert 480000000<=key<483000000
    jobs=[pool.submit(exam_life,key,l,rounds,arm) for l in range(lives)]
    raw,alt,ev=zip(*(j.result() for j in jobs))
    y,rel,on,swap,indep=np.stack(ev).transpose(2,0,1).copy()
    assert np.array_equal(swap==2,y==2)
    counts=[np.bincount(v.ravel(),minlength=3).tolist() for v in (y,swap,indep)]
    transition=np.bincount((y*3+swap).ravel(),minlength=9).reshape(3,3).tolist()
    life,trial=np.nonzero(y<2)
    def obs(x):
        return torch.as_tensor(base.normalizer.transform(x),device=base.device,dtype=torch.float32)
    xl=base.model.input_proj(obs(np.stack([v[0] for v in raw])))
    full=[];before=[];state=None
    for j in range(rounds):
        z,state=base.model.recurrent(xl[:,j*160:(j+1)*160],state)
        before.append(state)
        full.append(z)
    pre=torch.stack([torch.zeros_like(state)]+before[:-1],dim=2)
    start=pre[:,life,trial].repeat_interleave(3,dim=1).contiguous()
    orig=base.model.latent(torch.cat(full,dim=1)).contiguous()
    twins=obs(np.concatenate([np.stack(a) for a in alt if a]).reshape(3*len(life),WIDTH,-1))
    alt_state,_=base.model.recurrent(base.model.input_proj(twins),start)
    twin_latent=base.model.latent(alt_state).contiguous()
    ref=orig.reshape(lives,rounds,160,24)[life,trial,:WIDTH]
    torch.testing.assert_close(twin_latent[::3],ref,rtol=2e-5,atol=1e-5)
    lag=rel[life,trial,None]-640*(1+np.arange(WIDTH))
    mask=(lag>=240*16)&(lag<=540*16)
    assert np.all(mask.sum(1)>=7) and not mask[:,-1].any()
    def pack(h):return Sound(h,y,rel,on,BANDS[3])
    q=Panel(pack(orig),twin_latent,life,trial,mask)
    others=[pack(encode(base,np.stack([v[t] for v in raw]))) for t in (1,2)]
    return q,others,dict(seed=key,prior=PRIOR[arm],counts=counts,transition=transition)

@torch.inference_mode()
def score(pop,rank,panel,stopped,fork):
    q,others,info=panel
    y=q.sound.outcomes
    probe,req,t=diagnose(pop.genes,q)
    raw=accounts(req,y,q.sound.releases,3840,8640,20000,160,640,9600)
    np.testing.assert_array_equal(t.hit.sum(2),raw[:,:,4]+raw[:,:,5])
    np.testing.assert_array_equal(net(t,t.hit.sum(0)-t.hit,2.,80)*10000,raw[:,:,0]*UNIT)
    np.testing.assert_array_equal(replay(t,[2.],80)[0,0]<0,raw[:,:,1]<0)
    d=dict(rank=rank,seats=[],pond=pond(t,y,RES[3]),panel=info,
           representative=pick_local(pop,rank,fork) if stopped else None)
    for i,row in enumerate(raw):
        d['seats'].append(dict(line=pop.lineage[i],clued=score_row(row,y),probe=probe[i]))
    for s,test in zip(others,w.EXAMS[1:]):
        for i,row in enumerate(evaluate(pop.genes,s)):
            d['seats'][i][test]=score_row(row,y)
    for m in d['seats']:
        m['role'],m['paired']=label_trial(m,y)
        checks(m,y.shape[1])
        m['drop']={k:m['clued'][k]-m['swap'][k] for k in KINDS}
    d['exchange']=exchange([m['role'] for m in d['seats']],t,y,RES[3])
    return d

def evaluate_point(base,pool,path,cfg,g,confirm):
    start=time.perf_counter()
    r=cfg['rep']
    pops,log=load(path,g)
    groups={k:dict() for k in pops if '_B3' in k}
    n,t=(3,28) if cfg['smoke'] else (8,100)
    for island in (*ARMS,'Coast'):
        local=island!='Coast'
        key=seed(r,(8 if local else 10)+int(confirm),3,g)
        p=build(base,pool,key,island,n,t)
        for k in groups:
            if local and k.split('_')[0]!=island:continue
            groups[k]['local' if local else 'coast']=score(pops[k],log['records'][k]['rank'],p,
                                                         k.endswith('_stop'),cfg['fork'])
            time.sleep(.05)
        del p
    return dict(rep=r,g=g,confirm=confirm,groups=groups,source=file_hash(path/f'g{g:02d}.npz'),
                seconds=time.perf_counter()-start)

def resident(m,fork):
    return bool(m['line']['arrival']) and m['line']['local_birth']>fork

def behavior(m,kind):
    c=m['clued']
    return (c['net']>0 and c['survival']>=5 and c['false_open']<=.15 and
            c[kind]>=.40 and c['late' if kind=='early' else 'early']<.15)

def candidates(screen,confirm,fork=240):
    for k,docs in screen['groups'].items():
        arm=k.split('_')[0]
        for i in range(8):
            pair={test:[d['groups'][k][test]['seats'][i] for d in (screen,confirm)]
                  for test in ('local','coast')}
            m=pair['local'][0]
            assert all(x['line']==m['line'] for l in pair.values() for x in l)
            local=resident(m,fork)
            reasons=[]
            for kind in KINDS:
                if all(x['role']==kind for x in pair['coast']):reasons.append('coast_'+kind)
                if all(behavior(x,kind) for x in pair['local']):reasons.append('local_'+kind)
            if any(all(x['role']=='dual' for x in q) for q in pair.values()):reasons.append('dual')
            if local and (m['qualified'] or pair['coast'][0]['qualified']):reasons.append('screen')
            if reasons and (local or any(v.startswith('coast') for v in reasons) or 'dual' in reasons):
                yield k,i,reasons

def gap_life(key,l,arm,jitter,rounds=100):
    gain,hist=w.calibration(key,l)
    lens=np.full(rounds,160)
    if jitter:lens+=w.rng(key,l,77).permutation(np.array([-20,20]*(rounds//2)))
    raw=[];events=[]
    for j,n in enumerate(lens):
        sc=scene(key,l,j,arm)
        wave=w.render(sc,sc.outcome)
        if n>160:
            rnd=w.rng(key,l,5,j)
            w.background(rnd,160*w.HOP)
            mult=rnd.uniform(.8,1.18)
            bg=w.background(w.rng(key,l,5,j),n*w.HOP)
            wave=np.concatenate((wave,mult*bg[160*w.HOP:]))
        else:wave=wave[:n*w.HOP]
        raw.append(w.hear(wave,gain,hist))
        hist=wave[-2*w.HOP:]
        events.append((n,sc.outcome,sc.release or -1,sc.onset+9))
    return np.concatenate(raw),np.asarray(events)

def intervention(base,g,panels):
    out={}
    for jitter,(waves,ev) in enumerate(panels):
        for mode in (('normal',) if jitter else ('normal','sham','gated','all')):
            val=cuts.predict(base,g,waves,ev,mode)
            if mode=='normal':ref=val
            if mode=='sham':np.testing.assert_array_equal(ref,val)
            rows=np.stack([cuts.replay(score>0,t) for score,t in zip(val,ev)])
            d=metrics(rows,ev[:,:,1])
            d['changed_actions']=int(np.count_nonzero((ref>0)!=(val>0)))
            out['gap' if jitter else mode]=d
    return out

def passed(block,test,kind):
    data=block[test]
    gap=data['gap']
    pair=block['paired']['all']
    return (gap['net']>0 and gap['survival']>=5 and gap['false_open']<=.15 and gap[kind]>=.40
            and data['sham']['changed_actions']==0 and pair['action_disagreements']==0
            and pair['max_score_gap']<1e-5)

def controls(base,pool,path,cfg,screen,confirm):
    r=cfg['rep']
    state,_=load(path,cfg['finish'])
    jobs=list(candidates(screen,confirm,cfg['fork']))
    print('controls',r,len(jobs),flush=True)
    out={}
    for arm in ARMS:
        targets=[v for v in jobs if v[0].startswith(arm+'_')]
        if not targets:continue
        panels={}
        for test,site in [('local',arm),('coast','Coast')]:
            key=seed(r,12 if test=='local' else 13,3,cfg['finish'])
            panels[test]=[]
            for gap in (False,True):
                futures=[pool.submit(gap_life,key,l,site,gap) for l in range(8)]
                panels[test].append(tuple(map(np.stack,zip(*(x.result() for x in futures)))))
        for k,i,reasons in targets:
            tag=k+'_'+str(i+1)
            part=path/f'control_{tag}.json'
            if not part.exists():
                g=state[k].genes[i:i+1]
                block=dict(group=k,slot=i+1,line=state[k].lineage[i],reasons=reasons,
                           paired=cuts.same_background(base,g,seed(r,14,3,cfg['finish'])))
                for test,p in panels.items():block[test]=intervention(base,g,p)
                block['checks']={kind:all(passed(block,test,kind) for test in panels) for kind in KINDS}
                atomic_text(part,block)
            out[tag]=read(part)
            print('checked',r,tag,out[tag]['checks'],flush=True)
    return out

def run(base,r,smoke):
    path=ROOT/('smoke_v1' if smoke else f'r{r}')
    cfg=read(path/'config.json')
    assert cfg==metadata(base,r,smoke)
    files=['p7b_exams.py','p6b_probe.py','p6b_exams.py','pilot5.py','p4_controls.py']
    hashes={f:file_hash(HERE/f) for f in files}
    lock=path/'exam_config.json'
    if lock.exists():assert read(lock)==hashes
    else:atomic_text(lock,hashes)
    with ThreadPoolExecutor(2) as pool:
        for t in [*((4,8) if smoke else POINTS),'confirm']:
            confirm=t=='confirm'
            g=cfg['finish'] if confirm else t
            target=path/f'exam_{t}.json'
            if not target.exists():
                d=evaluate_point(base,pool,path,cfg,g,confirm)
                atomic_text(target,d)
                print('exam',r,t,round(d['seconds'],2),
                      [(lab,round(max(m['clued']['late'] for m in q['coast']['seats']),3))
                       for lab,q in d['groups'].items()],flush=True)
        old,new=[read(path/f'exam_{t}.json') for t in [cfg['finish'],'confirm']]
        block=controls(base,pool,path,cfg,old,new) if not smoke else {}
    atomic_text(path/'controls.json',block)
    print('done',r,len(block),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--reps',type=int,nargs='+',choices=range(3),default=[0,1,2])
    args=ap.parse_args()
    base,_=frozen()
    for rep in ([0] if args.smoke else args.reps):
        run(base,rep,args.smoke)
