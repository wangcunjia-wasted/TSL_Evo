"""Pilot 4. No supervised audit inputs. One-way synchronous copying, paired controls."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from probe import frozen, encode, A_MIN
from p3_core import (torch, np, HERE, DEVICE, ZONES, w, initial, accounts,
                     metrics, Sound, submit, forward as passive)
from pilot3 import Population, atomic_text, fingerprint, save, load
from p4_gru import forward

BANDS = (ZONES[0],replace(ZONES[1],name='B1',cost=.55),
         replace(ZONES[1],name='B2',cost=1.10),ZONES[1])
ARMS = ('elite','rank','p2')
ROOT = 41000000


def key(rep, purpose, band, gen):
    if not (0<=rep<100 and 0<=purpose<10 and 0<=band<4 and 0<=gen<10000):
        raise ValueError('stream')
    return ROOT+rep*1000000+purpose*100000+band*10000+gen


def name(arm, z, mode='on'):
    return f'{arm}_B{z}_{mode}'


def birth(rep,z,cal):
    p2 = initial(ROOT+rep,z,cal)[2]
    g = np.zeros((8,1089),np.float32)
    g[:,:209] = p2[:,:209]
    g[:,273:] = np.random.default_rng(key(rep,2,z,0)).uniform(-8**-.5,8**-.5,(8,816))
    return {'elite':g,'rank':g,'p2':p2}


def scores(g,h):
    if g.shape[1]==609:
        return passive(g,h)[0]
    return forward(g,h)[0]


def evaluate(g,s,trace=False):
    b=s.biome
    batch=8 if g.shape[1]==609 else max(1,224//len(s.outcomes))
    f=np.concatenate([(scores(g[i:i+batch],s.latent)>0).cpu().numpy()
                      for i in range(0,len(g),batch)])
    rows=accounts(f,s.outcomes,s.releases,b.warm_ms*16,b.end_ms*16,
                  round(b.cost*10000),160,640,9600)
    return (rows,f) if trace else rows


def clip(g):
    np.clip(g,-5,5,out=g) if g.shape[-1]==1089 else np.clip(g[...,:601],-5,5,out=g[...,:601])
    if g.shape[-1]==609:
        np.clip(g[...,601:],A_MIN,0,out=g[...,601:])
    return g


def mutations(rep,z,gen,width):
    # Draw full 1089 even for P2, so shared head coordinates stay paired.
    genr=np.random.default_rng(key(rep,3,z,gen))
    unit=genr.standard_normal((26,1089)).astype(np.float32)[:,:width]
    sd=np.full(width,.035,np.float32)
    sd[208]=.04
    if width==609:
        sd[409:601]=.08
        sd[601:]=.35
    else:
        sd[209:273]=.08
    scales=np.array([.3,1.,2.5]*8+[.3,.3],np.float32)
    return unit*sd*scales[:,None]


def rank_direction(pay, delta, omit):
    # Omit both members of each pair replaced by immigration. Midranks cancel ties.
    valid=np.ones(24,bool)
    valid[omit]=False
    x=pay[8:].reshape(24,2)[valid].ravel()
    mid=((x[:,None]>x).sum(1)+.5*((x[:,None]==x).sum(1)-1))/(len(x)-1)-.5
    gap=mid[::2]-mid[1::2]
    return (.8*gap@delta[:24][valid]/np.sqrt(len(gap))).astype(np.float32)


def plan(rep,z,gen,arm,mode,local,src):
    def child(slot, ancestor=None, migrant=False):
        ident=f'{arm}/{mode}/{z}/{gen}/{slot}'
        return dict(id=ident,parent=ancestor['id'] if ancestor else None,
                    arrival=ident if migrant else (ancestor['arrival'] if ancestor else None),
                    local_birth=gen if ancestor and not migrant else -1)
    if gen==0:
        return local.genes,[child(i) for i in range(8)],[],None
    dg=mutations(rep,z,gen,local.genes.shape[1])
    parent=np.repeat(np.arange(8),6)
    pool=local.genes.copy()
    meta=list(local.lineage)
    if arm=='rank':
        # Slot 7 is the search center, the other seven are retained elites.
        parent[:]=7
    base=pool[parent]
    off=clip(base+np.stack([dg[:24],-dg[:24]],axis=1).reshape(base.shape))
    p=np.vstack((pool,off))
    meta.extend(child(i+8,meta[j]) for i,j in enumerate(parent))
    omit=[]
    if src is not None:
        omit=(np.random.default_rng(key(rep,4,z,gen)).permutation(8)[:2]*3).tolist()
        for i,pair in enumerate(omit):
            j=8+2*pair
            p[j]=src.genes[i]
            p[j+1]=clip(p[j]+dg[24+i])
            for slot in (j,j+1):
                meta[slot]=child(slot,src.lineage[i],True)
    return p,meta,omit,dg


def step(rep,z,gen,arm,mode,local,src,s):
    start=time.perf_counter()
    p,meta,omit,dg=plan(rep,z,gen,arm,mode,local,src)
    r=evaluate(p,s)
    pay=r[:,:,0].sum(1)
    keys=np.random.default_rng(key(rep,5,z,gen)).permutation(len(p))
    order=np.lexsort((keys,-pay))
    top=order[:7 if arm=='rank' else 8]
    slots=[8+2*i+j for i in omit for j in range(2)]
    genes=p[top].copy()
    line=[meta[i] for i in top]
    mid=None
    if arm=='rank':
        winner=int(top[0])
        if gen==0 or (winner in slots and pay[winner]>max(np.delete(pay,slots))):
            center=p[winner]
            mid=meta[winner]
        else:
            d=rank_direction(pay,dg,omit)
            center=clip(p[7]+d)
            mid=meta[7]
            if not np.array_equal(center,p[7]):
                mid=dict(id=f'{arm}/{mode}/{z}/{gen}/mean',parent=mid['id'],
                         arrival=mid['arrival'],local_birth=gen)
        genes=np.vstack((genes,center))
        line.append(mid)
    log=dict(top=top.tolist(),line=line,entrants=[meta[i] for i in slots],slots=slots,
             strict=sum(int(pay[i]>pay[top[-1]]) for i in slots if i in top),
             tied=sum(int(pay[i]==pay[top[-1]]) for i in slots if i in top),
             train=metrics(r[top[0]],s.outcomes),frames=int(np.prod(r.shape[:2]))*s.latent.size(1),
             seed=key(rep,1,z,gen),seconds=time.perf_counter()-start)
    return Population(genes,line),log,r


def streams(pool,rep,gen,n,rounds):
    return [submit(pool,key(rep,1,z,gen),n,b,0,rounds) for z,b in enumerate(BANDS)]


def batch_sound(base,sets):
    jobs=[job.result() for group in sets for job in group]
    waves,y=zip(*jobs)
    n=len(sets[0])
    y=np.array(y)
    h=encode(base,waves)
    for z,b in enumerate(BANDS):
        sl=slice(n*z,n*(z+1))
        yield Sound(h[sl],*(y[sl,:,i].copy() for i in range(3)),b)


def run(path,rep,gens,smoke=False,resume=False,until=None):
    base,_=frozen()
    fork,extra,short,lives,rounds=(4,4,4,2,4) if smoke else (gens,16,40,4,100)
    files=[Path(__file__),HERE/'p4_gru.py',HERE/'p3_core.py',HERE/'pilot3.py',
           HERE/'pilot2.py',HERE/'probe.py',Path(w.__file__)]
    cfg=dict(fork=fork,finish=fork+extra,short=short,lives=lives,rounds=rounds,rep=rep,
             bands=[vars(b) for b in BANDS],smoke=smoke,frozen=fingerprint(base),
             torch=str(torch.__version__),device=str(DEVICE),
             files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    gen,state=0,{}
    if resume:
        if json.loads((path/'config.json').read_text())!=cfg:
            raise RuntimeError('incompatible checkpoint')
        while (path/f'g{gen:02d}.npz').exists():
            gen+=1
        if gen:
            state,_=load(path,gen-1)
    else:
        path.mkdir(exist_ok=False,parents=True)
        atomic_text(path/'config.json',cfg)
    last=min(until or cfg['finish'],cfg['finish'])
    if gen>last:
        return
    with ThreadPoolExecutor(5) as pool:
        if gen==0:
            cal=[submit(pool,key(rep,0,z,0),2,b,0,rounds) for z,b in enumerate(BANDS)]
            heads=[birth(rep,z,s.latent) for z,s in enumerate(batch_sound(base,cal))]
        jobs=streams(pool,rep,gen,lives,rounds)
        for g in range(gen,last+1):
            started=time.perf_counter()
            sounds=list(batch_sound(base,jobs))
            if g<last:
                jobs=streams(pool,rep,g+1,lives,rounds)
            t0=time.perf_counter()-started
            nxt,logs,ledger={},{},{}
            for z,s in enumerate(sounds):
                modes=['on']
                if z==3:
                    modes+=['off']+(['stop'] if g>fork else [])
                for arm in ARMS:
                    if g>short and arm=='p2':
                        continue
                    for mode in modes:
                        k=name(arm,z,mode)
                        prev=name(arm,z) if g==fork+1 and mode=='stop' else k
                        local=state[prev] if g else Population(heads[z][arm],[])
                        src=state[name(arm,z-1)] if z and g and g%4==0 and mode=='on' else None
                        nxt[k],logs[k],ledger[k]=step(rep,z,g,arm,mode,local,src,s)
                        if z==3 and g<4:
                            np.testing.assert_array_equal(ledger[k],ledger[name(arm,z)])
            took=time.perf_counter()-started
            save(path,g,nxt,logs,ledger,took,t0)
            state=nxt
            if g%4==0 or g<4:
                print(f'g{g:03d} {took:.2f}s',[[round(logs[name(a,z)]['train']['net'],3)
                       for z in range(4)] for a in ARMS[:2]],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--gens',type=int,default=240,choices=[160,240,400])
    ap.add_argument('--rep',type=int,default=0,choices=range(10))
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--until',type=int)
    args=ap.parse_args()
    dest='pilot4_smoke' if args.smoke else f'pilot4_g{args.gens}_r{args.rep}'
    run(HERE/'runs'/dest,90 if args.smoke else args.rep,args.gens,args.smoke,args.resume,args.until)
