"""Pilot 6B paired, no-feedback evolution. No read path from the diagnostics."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from pilot4 import (HERE, BANDS, Population, batch_sound, birth, torch, scores, clip,
                    frozen, fingerprint, submit, save, load, atomic_text, w)
from p6_physics import UNIT, net, replay, rates, trace, features

ROOT=HERE/'runs'/'pilot6b'
RES={'A':(64,80,80,80),'B':(64,80,80,36),'C':(64,36,36,36),'D':(64,36,36,36)}
POINTS=(0,40,80,120,160,200,240,256)
Z1=slice(1049,1057)
Z2=slice(1073,1081)


def seed(rep,kind,z,g):
    if not (0<=rep<3 and 0<=kind<20 and 0<=z<4 and 0<=g<=256):
        raise ValueError('stream')
    return 420000000+rep*100000+kind*2000+z*300+g


def noise(rep,kind,z,g):
    return np.random.default_rng(seed(rep,kind,z,g))


def chrono(raw,rng):
    x=raw.copy()
    u=(np.arange(8)[None,:]+rng.random((8,8)))/8
    tau=.06*(4/.06)**u
    for row in tau:
        rng.shuffle(row)
    b=-np.log(np.expm1(.04/tau))
    x[:,Z1]=x[:,Z2]=b/2
    return x,tau


def schedule(rep,z,g):
    rng=noise(rep,3,z,g)
    delta=rng.standard_normal((26,1089)).astype(np.float32)
    sd=np.full(1089,.035,np.float32)
    sd[208]=.04
    sd[209:273]=.08
    delta*=sd
    delta*=np.array([.3,1,2.5]*8+[.3,.3],np.float32)[:,None]
    return (delta,noise(rep,4,z,g).permutation(8),noise(rep,5,z,g).permutation(56),
            noise(rep,6,z,g).permutation(8)[:2],noise(rep,7,z,g).permutation(8))


def inputs(rep,g,pool,n,rounds,kind=1):
    return [submit(pool,seed(rep,kind,z,g),n,b,0,rounds) for z,b in enumerate(BANDS)]


def start(rep,z,h):
    raw=birth(70+rep,z,h)['elite']
    multi,tau=chrono(raw,noise(rep,2,z,0))
    assert np.all(raw[:,209:273]==0)
    return raw,multi,tau


def make_pool(pop,plan,donors=None):
    d,_,_,seats,_=plan
    base=np.repeat(pop.genes,6,axis=0)
    delta=np.stack((d[:24],-d[:24]),axis=1).reshape(base.shape)
    x=np.vstack((pop.genes,clip(base+delta)))
    incoming={}
    if donors is not None:
        src,rank=donors
        for j,(i,r) in enumerate(zip(seats,rank[:2])):
            k=int(8+6*i)
            x[k]=src.genes[r]
            x[k+1]=clip(x[k]+d[24+j])
            incoming[k]=incoming[k+1]=src.lineage[r]['id']
    return x,incoming


def sweep(t,price,energy,plan):
    _,order,ties,_,rankkey=plan
    selected=np.arange(8)
    counts=t.hit[:8].sum(0)
    pays=np.zeros(t.hit.shape[:2],np.int64)
    gains=np.zeros(8,np.int64)
    weights=rates(energy).cumsum()
    def potential(ix):
        return weights[t.hit[ix].sum(0)].sum()-round(UNIT*price)*(t.pre[ix]+t.post[ix]).sum()
    before=potential(selected)
    if len(t.hit)>8:
        for i in order:
            ix=np.r_[i,8+6*i:14+6*i]
            opp=counts-t.hit[i]
            # Only the seven seats other than i are opponents.
            sub=t._replace(fired=None,hit=t.hit[ix],pre=t.pre[ix],post=t.post[ix])
            pays[ix]=net(sub,opp,price,energy)
            values=pays[ix].sum(1)
            gains[i]=values.max()-values[0]
            if gains[i]>0:
                tied=ix[values==values.max()]
                k=tied[ties[tied].argmin()]
                counts+=t.hit[k]-t.hit[i]
                selected[i]=k
    else:
        pays=net(t,counts-t.hit,price,energy)
    assert potential(selected)-before==gains.sum()
    final=t.take(selected)
    final_pay=net(final,counts-final.hit,price,energy)
    if energy==80:
        np.testing.assert_array_equal(final_pay,pays[selected])
    rank=np.lexsort((rankkey,-final_pay.sum(1)))
    return selected,pays,gains,final_pay,rank


def finish(label,g,genomes,pop,incoming,selected):
    line=[]
    for i,idx in enumerate(selected):
        if g and idx==i:
            line.append(pop.lineage[i])
            continue
        uid=f'{label}/{g}/{idx}'
        migrant=idx in incoming
        prior=pop.lineage[i] if g else {}
        line.append(dict(id=uid,parent=incoming.get(idx,prior.get('id')),
                         arrival=uid if migrant else prior.get('arrival'),
                         local_birth=g if g and not migrant else -1))
    return Population(genomes[selected].copy(),line)


def calculate(req,s,z,energy,plan):
    b=BANDS[z]
    t=trace(req,s,b)
    sel,pays,gains,final,rank=sweep(t,b.cost,energy,plan)
    dead=replay(t.take(sel),[b.cost],energy)[0,0]
    info=features(t,s.outcomes)
    ledger=np.stack([pays,info['opens'],info['early'],info['late'],info['false_rounds']],axis=2)
    rec=dict(selected=sel.tolist(),rank=rank.tolist(),gains=gains.tolist(),
             pay=final.tolist(),death=dead.tolist(),alive=int((dead<0).sum()),
             net=float(final.mean()/(UNIT*s.outcomes.shape[1])),energy=energy,
             frames=int(req.size),order=plan[1].tolist(),
             hits=[int(info[m][sel].sum()) for m in ('early','late')])
    return sel,rec,ledger


def file_hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def metadata(base,rep,smoke):
    files=[Path(__file__),*[HERE/n for n in ('p6_physics.py','p4_gru.py','pilot4.py','pilot3.py',
            'p3_core.py','pilot2.py','probe.py')],Path(w.__file__)]
    return dict(rep=rep,smoke=smoke,fork=4 if smoke else 240,finish=8 if smoke else 256,
             rounds=4 if smoke else 100,lives=2 if smoke else 4,device=str(base.device),
             torch=str(torch.__version__),base=fingerprint(base),resources={k:list(v) for k,v in RES.items()},
             files={f.name:file_hash(f) for f in files},bands=[vars(b) for b in BANDS])


@torch.inference_mode()
def evolve(base,rep,smoke=False):
    cfg=metadata(base,rep,smoke)
    path=ROOT/('smoke' if smoke else f'r{rep}')
    path.mkdir(parents=True,exist_ok=True)
    conf=path/'config.json'
    if conf.exists():
        assert json.loads(conf.read_text())==cfg,'incompatible run'
    else:
        atomic_text(conf,cfg)
    first=0
    while (path/f'g{first:02d}.npz').exists():
        first+=1
    if first>cfg['finish']:
        return
    print('start',rep,first,time.strftime('%H:%M:%S'),flush=True)
    prev={}; log={}
    with ThreadPoolExecutor(2) as pool:
        if first:
            prev,log=load(path,first-1)
        else:
            cal=batch_sound(base,inputs(rep,0,pool,2,cfg['rounds'],0))
            init=[start(rep,z,s.latent) for z,s in enumerate(cal)]
        work=inputs(rep,first,pool,cfg['lives'],cfg['rounds'])
        for g in range(first,cfg['finish']+1):
            t0=time.perf_counter()
            sounds=list(batch_sound(base,work))
            if g<cfg['finish']:
                work=inputs(rep,g+1,pool,cfg['lives'],cfg['rounds'])
            audio=time.perf_counter()-t0
            state={}; logs={}; ledger={}
            for z,s in enumerate(sounds):
                plan=schedule(rep,z,g)
                cache={}; results={}
                for a,prices in RES.items():
                    for stopped in ([False,True] if z==3 and g>cfg['fork'] else [False]):
                        lab=f'{a}{z}'+('_stop' if stopped else '')
                        origin=f'{a}{z}' if stopped and g==cfg['fork']+1 else lab
                        old=prev.get(origin)
                        donors=None
                        if g and z>0 and g%4==0 and not stopped:
                            src=f'{a}{z-1}'
                            donors=prev[src],log['records'][src]['rank']
                        if not g:
                            x=init[z][int(a!='D')]
                            incoming={}
                        else:
                            x,incoming=make_pool(old,plan,donors)
                        # Only byte-identical candidate tensors within this zone and generation share a forward.
                        identity=hashlib.sha256(x.tobytes()).digest()
                        if identity not in cache:
                            cache[identity]=(scores(x,s.latent)>0).cpu().numpy()
                            time.sleep(.035)
                        req=cache[identity]
                        token=(identity,prices[z])
                        if token not in results:
                            results[token]=calculate(req,s,z,prices[z],plan)
                        sel,rec,ledger[lab]=results[token]
                        nxt=finish(lab,g,x,old,incoming,sel)
                        state[lab]=nxt
                        logs[lab]=dict(rec,line=nxt.lineage,incoming=incoming,
                                       stream=seed(rep,1,z,g),hash=identity.hex())
                if g==0:
                    assert len(cache)==2
                    u,v=cache.values()
                    np.testing.assert_array_equal(u,v)
                if z==0:
                    for a in 'BC':
                        np.testing.assert_array_equal(state[a+'0'].genes,state['A0'].genes)
                if z in (1,2):
                    np.testing.assert_array_equal(state['A'+str(z)].genes,state['B'+str(z)].genes)
            elapsed=time.perf_counter()-t0
            save(path,g,state,logs,ledger,elapsed,audio)
            prev,log=state,dict(records=logs)
            if g%8==0 or g<4 or smoke:
                print('r',rep,'gen',g,round(elapsed,2),'s',[(k,round(q['net'],3),q['hits'][1]) for k,q in logs.items() if k[1]=='3'],flush=True)
    print('done',rep,time.strftime('%H:%M:%S'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--reps',type=int,nargs='+',choices=range(3),default=[0,1,2])
    args=ap.parse_args()
    base,_=frozen()
    for rep in ([0] if args.smoke else args.reps):
        evolve(base,rep,args.smoke)
