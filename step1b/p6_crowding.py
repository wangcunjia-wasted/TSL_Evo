"""Read-only reconstruction of Pilot 4, plus a matched, previously unheard development panel."""
import json
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pilot4 import (HERE, BANDS, np, torch, frozen, fingerprint, submit, scores, atomic_text,
                    accounts, load, key, w)
from p3_core import listen
from p6_physics import trace, features, UNIT, replay, net, merge

OUT=HERE/'runs'/'pilot6_a'
AGES=(0,40,80,240)


def source(rep):
    return HERE/'runs'/f'pilot4_g240_r{rep}'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_source(base,rep):
    cfg=json.loads((source(rep)/'config.json').read_text())
    assert cfg['rep']==rep and not cfg['smoke'] and cfg['finish']==256
    assert cfg['frozen']==fingerprint(base)
    for name,digest in cfg['files'].items():
        assert sha(HERE/name if name!='world.py' else HERE.parent/'step1a'/name)==digest,name
    assert all(b.early_s==1.04 and b.late_s==1.84 for b in BANDS)


def sound(base,pool,seed,n,condition=0,z=3):
    assert seed>=41000000
    return listen(base,submit(pool,seed,n,BANDS[z],condition,100),BANDS[z])


def audit_pool(req,s,b):
    t=trace(req,s,b)
    old=accounts(req,s.outcomes,s.releases,b.warm_ms*16,b.end_ms*16,
                 round(b.cost*10000),160,640,9600)
    m=features(t,s.outcomes)
    for col,k in enumerate(('opens','early','late','false_rounds'),3):
        np.testing.assert_array_equal(m[k],old[:,:,col])
    k=t.hit.sum(0)
    overlap={}
    for y,label in enumerate(('early','late')):
        counts=k[s.outcomes==y]
        overlap[label]=np.bincount(counts,minlength=9).tolist()
    out=dict(opens=float(m['opens'].mean()/100),overlap=overlap,
             crowded=int((k>=4).sum()),claimed=int((k>=1).sum()),
             food=int((s.outcomes<2).sum()),lives=len(s.outcomes))
    for size in (80,36):
        p=net(t,k-t.hit,b.cost,size)
        dead=replay(t,[b.cost],size)[0,0]
        if size==80:
            np.testing.assert_array_equal(p*10000,old[:,:,0]*UNIT)
            np.testing.assert_array_equal(dead<0,old[:,:,1]<0)
            np.testing.assert_array_equal((p>0)&(dead<0),(old[:,:,0]>0)&(old[:,:,1]<0))
        alive=(dead<0).sum(0)
        out[str(size)]=dict(net=float(p.mean()/(UNIT*100)),over_silence=float(p.mean()/(UNIT*100)+1),
                            alive=alive.tolist(),extinct=int((alive==0).sum()),
                            alive_count=int(alive.sum()),beats_silence=int((p.mean(1)>-UNIT*100).sum()))
    return out,old


def birth_check(genes,s):
    a=scores(genes,s.latent).cpu().numpy()
    b=scores(genes.copy(),s.latent).cpu().numpy()
    combined=merge(a,b)
    for q in (b,combined):
        assert np.array_equal(q.view('u4'),a.view('u4')) and np.isfinite(q).all()
        assert np.array_equal(q>0,a>0)
    t=trace(a>0,s,BANDS[3])
    c=trace(combined>0,s,BANDS[3])
    for x,y in zip(t,c):
        np.testing.assert_array_equal(x,y)
    for size in (36,80):
        np.testing.assert_array_equal(replay(t,[2.,1.1,.55],size),replay(c,[2.,1.1,.55],size))
        for price in (2.,1.1,.55):
            np.testing.assert_array_equal(net(t,t.hit.sum(0)-t.hit,price,size),
                                          net(c,c.hit.sum(0)-c.hit,price,size))
    return int(a.size)


@torch.inference_mode()
def run():
    base,_=frozen()
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(1) as pool:
        for rep in range(3):
            check_source(base,rep)
            new=sound(base,pool,310001000+rep,8)
            oldpop=load(source(rep),256)[0]['elite_B3_stop']
            checked=birth_check(oldpop.genes,new)
            print('exact copy passed',rep,checked,flush=True)
            rows=[]
            for g in AGES:
                path=source(rep)/f'g{g:02d}.npz'
                state,log=load(source(rep),g)
                for z,b in enumerate(BANDS):
                    name=f'elite_B{z}_on'
                    genes=state[name].genes
                    rec=log['records'][name]
                    assert rec['seed']==key(rep,1,z,g)
                    s=sound(base,pool,rec['seed'],4,z=z)
                    original,account=audit_pool((scores(genes,s.latent)>0).cpu().numpy(),s,b)
                    with np.load(path,allow_pickle=False) as f:
                        np.testing.assert_array_equal(f['counts_'+name][rec['top']],account)
                    paired,_=audit_pool((scores(genes,new.latent)>0).cpu().numpy(),new,b)
                    rows.append(dict(g=g,z=z,price=b.cost,archive=original,panel=paired,
                                     sha256=sha(path),train_seed=rec['seed']))
                    time.sleep(.08)
                print('crowding',rep,g,flush=True)
            atomic_text(OUT/f'crowd_{rep}.json',dict(rep=rep,panel_seed=310001000+rep,
                birth_frames=checked,rows=rows,physics=sha(HERE/'p6_physics.py'),
                code=sha(HERE/'p6_crowding.py')))


if __name__=='__main__':
    run()
