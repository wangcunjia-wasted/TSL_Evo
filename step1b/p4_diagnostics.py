"""Pilot 4 development checkpoints and lineage audit, read-only with respect to training."""
from concurrent.futures import ThreadPoolExecutor
import json
import time
import argparse
from pilot4 import (np, torch, HERE, BANDS, key, frozen, w, name, ARMS, evaluate, fingerprint,
                    batch_sound, submit, load, atomic_text, metrics, scores)
from p3_diagnostics import dissect, representative


def representatives(cfg,state,log,g):
    for k,pop in state.items():
        arm,z,mode=k.split('_')
        n=len(log['records'][k]['top'])
        yield k,int(z[-1]),pop,0
        if mode=='stop' and g==cfg['finish']:
            rank=next((i for i,m in enumerate(pop.lineage[:n])
                       if m['arrival'] and m['local_birth']>cfg['fork']),None)
            if rank is not None:
                yield k+'_local',3,pop,rank


def score_champions(cfg,base,path,g):
    pathout=path/f'exam_{g}.json'
    if pathout.exists():
        return json.loads(pathout.read_text())
    t=time.perf_counter()
    state,log=load(path,g)
    chosen=list(representatives(cfg,state,log,g))
    n=2 if cfg['smoke'] else 8
    result={k:dict(rank=i+1,ancestry=p.lineage[i]) for k,z,p,i in chosen}
    with ThreadPoolExecutor(5) as pool:
        for j,condition in enumerate(w.EXAMS):
            jobs=[submit(pool,key(cfg['rep'],6,z,g),n,b,j,cfg['rounds']) for z,b in enumerate(BANDS)]
            for z,s in enumerate(batch_sound(base,jobs)):
                for k,r,p,i in chosen:
                    if r!=z:
                        continue
                    rows,f=evaluate(p.genes[i:i+1],s,True)
                    obj=result[k]
                    obj[condition]=metrics(rows[0],s.outcomes)
                    obj[condition]['gain']=rows[0,:,0].tolist()
                    obj[condition]['death']=rows[0,:,1].tolist()
                    if j==0:
                        obj['actions']=dissect(f[0],s,rows[0])
    for k,d in result.items():
        d['survives']=d['clued']['net']>0 and d['clued']['survival']>n//2
        for other in ('swap','indep'):
            diff=np.subtract(d['clued']['gain'],d[other]['gain'])/(10000*cfg['rounds'])
            d['vs_'+other]=dict(mean=float(diff.mean()),positive=int((diff>0).sum()),
                                passes=bool(diff.mean()>=.30 and (diff>0).sum()>=7))
        d['needs_controls']=k.endswith('_local') and d['survives'] and (
            d['vs_swap']['passes'] or d['vs_indep']['passes'])
    doc=dict(results=result,seconds=time.perf_counter()-t,frames=len(result)*n*cfg['rounds']*160*3)
    atomic_text(pathout,doc)
    return doc


def verify(path,cfg):
    groups={}
    checked=0
    prev={}
    generations=[]
    for g in range(cfg['finish']+1):
        with np.load(path/f'g{g:02d}.npz',allow_pickle=False) as f:
            doc=json.loads(f['log'].item())
            records=doc['records']
            assert len(records)==(15 if g<=cfg['short'] else 10 if g<=cfg['fork'] else 12)
            for k,r in records.items():
                arm,band,mode=k.split('_')
                z=int(band[-1])
                counts=f['counts_'+k]
                checked+=int(np.prod(counts.shape[:2]))
                assert counts.shape==((56 if g else 8),cfg['lives'],9)
                pay=counts[:,:,0]
                cost=round(BANDS[z].cost*10000)
                np.testing.assert_array_equal(pay,100000*counts[:,:,4:6].sum(-1)
                                              -cost*counts[:,:,3]-10000*cfg['rounds'])
                order=np.lexsort((np.random.default_rng(key(cfg['rep'],5,z,g)).permutation(len(pay)),
                                  -pay.sum(1)))
                np.testing.assert_array_equal(order[:len(r['top'])],r['top'])
                assert r['seed']==key(cfg['rep'],1,z,g)
                assert len(r['slots'])==(4 if g and g%4==0 and z and mode=='on' else 0)
                if mode=='off' and g<4:
                    np.testing.assert_array_equal(counts,f['counts_'+name(arm,z)])
                if g:
                    local=prev[name(arm,z) if mode=='stop' and g==cfg['fork']+1 else k]['line']
                    for j,slot in enumerate(r['top']):
                        m=r['line'][j]
                        if slot<8:
                            assert m==local[slot]
                        elif slot in r['slots']:
                            assert m['arrival']==m['id'] and m['local_birth']==-1
                        else:
                            par=local[7 if arm=='rank' else (slot-8)//6]
                            assert m['parent']==par['id'] and m['arrival']==par['arrival']
                            assert m['local_birth']==g
                    if r['slots']:
                        src=prev[name(arm,z-1)]['line']
                        assert [e['parent'] for e in r['entrants']]==[src[j//2]['id'] for j in range(4)]
                    if arm=='rank':
                        m=r['line'][-1]
                        if m!=local[7] and m!=r['line'][0]:
                            assert m['parent']==local[7]['id'] and m['arrival']==local[7]['arrival']
                segment='main' if g<=cfg['fork'] else 'extension'
                a=groups.setdefault(segment+'_'+k,dict(sent=0,strict=0,tied=0,frames=0,
                    alive=0,beats_silence=0,profitable=0,active=0,seconds=0.,peak_train=-1e6))
                a['frames']+=r['frames']
                a['seconds']+=r['seconds']
                a['peak_train']=max(a['peak_train'],r['train']['net'])
                if r['slots']:
                    arrivals=counts[r['slots']]
                    avg=arrivals[:,:,0].mean(1)/(cfg['rounds']*10000)
                    a['sent']+=4
                    a['strict']+=r['strict']
                    a['tied']+=r['tied']
                    a['alive']+=int((arrivals[:,:,1]<0).sum())
                    a['active']+=int((arrivals[:,:,3].sum(1)>0).sum())
                    a['beats_silence']+=int((avg>-1).sum())
                    a['profitable']+=int((avg>0).sum())
            generations.append(dict(gen=g,seconds=doc['seconds'],net={k:r['train']['net'] for k,r in records.items()}))
            prev=records
    return dict(groups=groups,checked_lives=checked,frames=checked*cfg['rounds']*160,
                seconds=sum(v['seconds'] for v in generations),generations=generations)


def assess(path,follow=False):
    cfg=json.loads((path/'config.json').read_text())
    base,_=frozen()
    assert cfg['frozen']==fingerprint(base)
    points={cfg['fork'],cfg['finish'],cfg['short']}
    if not cfg['smoke']:
        points.update((80,160))
    exams={}
    for g in sorted(points):
        while not (path/f'g{g:02d}.npz').exists():
            if not follow:
                return
            time.sleep(4)
        d=score_champions(cfg,base,path,g)
        print('diagnostic',g,{k:round(q['clued']['net'],3) for k,q in d['results'].items()},flush=True)
        exams[g]=d
    report=verify(path,cfg)
    report['exams']=exams
    report['diagnostic_frames']=sum(e['frames'] for e in exams.values())
    report['pending_controls']=[k for k,d in exams[cfg['finish']]['results'].items() if d['needs_controls']]
    atomic_text(path/'pilot4_results.json',report)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--follow',action='store_true')
    ap.add_argument('--run',default='pilot4_g240_r0')
    args=ap.parse_args()
    if not args.run.startswith('pilot4_') or not args.run.replace('_','').isalnum():
        ap.error('bad run name')
    assess(HERE/'runs'/args.run,args.follow)

