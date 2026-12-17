"""Frozen residents only. All 96 variants per slot are independent single replacements."""
import json
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from p6_crowding import (np, torch, OUT, HERE, source, sound, check_source, BANDS,
                         load, frozen, scores, atomic_text, sha)
from p6_physics import (UNIT, COSTS, ARMS, SCALES, proposals, mutants, trace, features,
                        merge, replay, net, screen, confirmed)


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def archive(path,values):
    tmp=path.with_suffix('.writing')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**values)
    tmp.replace(path)


def parent(genes,s):
    score=scores(genes,s.latent).cpu().numpy()
    assert np.isfinite(score).all()
    req=score>0
    t=trace(req,s,BANDS[3])
    pr=features(t,s.outcomes)
    rivals=t.hit.sum(0)-t.hit
    pr['pay']=np.stack([net(t,rivals,c) for c in COSTS],axis=1)
    pr['death']=replay(t,COSTS)[:,0].transpose(1,0,2)
    return score,t,pr


def collect(score,seat,s,parents):
    assert np.isfinite(score).all()
    ref,t,pr=parents
    req=score>0
    x=trace(req,s,BANDS[3])
    p=t.take(seat)
    f=features(x,s.outcomes)
    f['lost_early']=((p.hit>x.hit)&(s.outcomes==0)).sum(2)
    f['different_open']=(p.fired!=x.fired).sum(2)
    f['different_request']=((ref[seat]>0)!=req).sum(2)
    others=t.hit.sum(0)-p.hit
    f['pay']=np.stack([net(x,others,c) for c in COSTS],axis=1)
    f['death']=replay(t,COSTS,36,x,seat)[:,np.arange(len(seat)),seat,:].transpose(1,0,2)
    for j,c in enumerate(COSTS):
        np.testing.assert_array_equal(f['pay'][:,j]-f['pay'][:,0],
                                      round((2-c)*UNIT)*f['opens'])
    return f


def evaluate_blocks(genes,delta,s,parents,ids=None,swap=False):
    # A is read-only. B uses the exact M0 tensor whenever the candidates coincide.
    out={a:[] for a in ARMS}
    base=parents[0]
    batch=192//len(s.outcomes)
    for a in ARMS:
        if a=='M2' and ids is None:
            continue
        idx=np.arange(768) if ids is None else ids[a]
        for start in range(0,len(idx),batch):
            p=idx[start:start+batch]
            i,j=p//96,p%96
            z=mutants(genes,delta,a,i,j)
            sc=scores(z,s.latent).cpu().numpy()
            norm=np.linalg.norm(z-genes[i],axis=1)
            def record(group,score):
                if swap:
                    t=trace(score>0,s,BANDS[3])
                    data=features(t,s.outcomes)
                else:
                    data=collect(score,i,s,parents)
                out[group].append(dict(idx=p,norm=norm,**data))
            if a!='M2':
                record(a,sc)
            if a=='M2' or (a=='M0' and ids is None):
                record('M2',merge(base[i],sc))
            time.sleep(.035)
    return {a:{k:np.concatenate([t[k] for t in seq]) for k in seq[0]}
            for a,seq in out.items() if seq}


def candidates(pack,pr):
    i=pack['idx']//96
    return screen((pack['late']-pr['late'][i]).sum(1),(pack['opens']-pr['opens'][i]).sum(1))


def compare(x,pr,y,new,sw,control):
    mask=candidates(x,pr)
    idx=x['idx'][mask]
    assert np.array_equal(idx,new['idx']) and np.array_equal(idx,sw['idx'])
    i=idx//96
    first=(x['pay'][mask]-pr['pay'][i]).sum(2)
    second=(new['pay']-control['pay'][i]).sum(2)
    hits=new['late'].sum(1)
    added=hits-control['late'][i].sum(1)
    assert (y==1).any()
    return confirmed(first,second,added[:,None],hits[:,None],sw['late'].sum(1)[:,None],
                     int((y==1).sum()))


def flatten(store,prefix,obj):
    for k,v in obj.items():
        store[prefix+'_'+k]=v


def run_one(rep,g,pool,base,cache):
    genpath=source(rep)/f'g{g:02d}.npz'
    genes=load(source(rep),g)[0]['elite_B3_stop' if g==256 else 'elite_B3_on'].genes
    genes.flags.writeable=False
    old=digest(genes)
    prefix=f'r{rep}_g{g}'
    target=OUT/(prefix+'.npz')
    ready=OUT/(prefix+'.json')
    if ready.exists():
        doc=json.loads(ready.read_text())
        assert digest(genes)==doc['parent'] and sha(target)==doc['data']
        return doc
    delta=proposals(rep)
    if 'initial' not in cache:
        cache['initial']=sound(base,pool,310002000+rep,4)
    s=cache['initial']
    parents=parent(genes,s)
    pr=parents[2]
    arrays={'y':s.outcomes}
    flatten(arrays,'parent',pr)
    screen_data=evaluate_blocks(genes,delta,s,parents)
    assert set(screen_data)==set(ARMS)
    ids={}
    for a,x in screen_data.items():
        np.testing.assert_array_equal(x['idx'],np.arange(768))
        flatten(arrays,'s_'+a,x)
        ids[a]=x['idx'][candidates(x,pr)]
    counts={a:len(ids[a]) for a in ARMS}
    print('screen',rep,g,counts,flush=True)
    passes={a:[0,0,0] for a in ARMS}
    if sum(counts.values()):
        if 'new' not in cache:
            cache['new']=sound(base,pool,310003000+rep,8)
            cache['swap']=sound(base,pool,310003000+rep,8,1)
        n,sw=cache['new'],cache['swap']
        np.testing.assert_array_equal(n.outcomes,sw.outcomes)
        np.testing.assert_array_equal(n.releases,sw.releases)
        arrays['new_y']=n.outcomes
        ctrl=parent(genes,n)
        rnd=parent(genes,sw)
        flatten(arrays,'new_parent',ctrl[2])
        flatten(arrays,'swap_parent',rnd[2])
        new=evaluate_blocks(genes,delta,n,ctrl,ids)
        swapped=evaluate_blocks(genes,delta,sw,rnd,ids,True)
        for a in new:
            mask=compare(screen_data[a],pr,n.outcomes,new[a],swapped[a],ctrl[2])
            passes[a]=mask.sum(0).tolist()
            flatten(arrays,'n_'+a,new[a])
            flatten(arrays,'w_'+a,swapped[a])
            arrays['passed_'+a]=mask
    assert old==digest(genes)
    archive(target,arrays)
    doc=dict(rep=rep,g=g,parent=old,source=sha(genpath),delta=digest(delta),
             data=sha(target),candidates=counts,passes=passes,
             screen_frames_per_group=768*64000,screen_unique_mutant_frames=5*768*64000,
             confirm_mutant_frames=sum(counts.values())*128000*2,
             confirm_parent_frames=8*128000*2 if sum(counts.values()) else 0,
             screen_seed=310002000+rep,confirm_seed=310003000+rep)
    atomic_text(ready,doc)
    print('complete',rep,g,passes,flush=True)
    return doc


@torch.inference_mode()
def run():
    base,_=frozen()
    OUT.mkdir(exist_ok=True)
    for r in range(3):
        check_source(base,r)
        proof=json.loads((OUT/f'crowd_{r}.json').read_text())
        assert proof['birth_frames']==1024000 and proof['physics']==sha(HERE/'p6_physics.py')
        assert proof['code']==sha(HERE/'p6_crowding.py')
    cfg=dict(hashes={p:sha(HERE/p) for p in ('pilot6_a.py','p6_physics.py','p6_crowding.py')},
             arms=list(ARMS),prices=list(COSTS),n=96,device=str(base.device),torch=str(torch.__version__),
             rule='initial+5, <=100 extra; wins both, new late increase, >=10 pp cue gap')
    conf=OUT/'config.json'
    if conf.exists():
        assert cfg==json.loads(conf.read_text())
    else:
        atomic_text(conf,cfg)
    docs=[]
    with ThreadPoolExecutor(1) as pool:
        caches=[{} for _ in range(3)]
        for r in range(3):
            docs.append(run_one(r,256,pool,base,caches[r]))
        if not any(sum(v) for d in docs for v in d['passes'].values()):
            print('zero confirmed, checking earlier residents',flush=True)
            for r in range(3):
                for g in (40,80,160):
                    docs.append(run_one(r,g,pool,base,caches[r]))
                caches[r].clear()
    atomic_text(OUT/'manifest.json',docs)
    print('finished',len(docs),flush=True)


if __name__=='__main__':
    run()
