"""Run scheduled sound trials, with separate live and fixed-horizon accounts."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np

from world import (HERE, HOP, FRAMES, CUE, DECIDE, SR, EXAMS, Collector, front, render,
                   hear, calibration, alternatives, scene, round_step)
from policies import Listener, DelayedReader, NAMES

REFERENCE = HERE.parent / 'step1_sandbox_audit'
sys.path.insert(0,str(REFERENCE))
import payoff_audit as reference

DEV, TEST = 731071, 940123
ROUNDS = 100


def require(ok, name):
    if not ok:
        raise ValueError(name)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def signature():
    files = [HERE / n for n in ['PROTOCOL.md','world.py','policies.py','audit.py','test_world.py']]
    files += [Path(front.__file__),REFERENCE/'payoff_audit.py',REFERENCE/'payoff_audit_v2.json']
    return {p.name:digest(p) for p in files}


def write(p, data):
    with p.open('x', encoding='utf8') as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def symbolic():
    raw = json.loads((REFERENCE/'payoff_audit_v2.json').read_text(encoding='utf8'))
    y,*cues = reference.simulate_three_exams()
    r = np.random.default_rng(20261214)
    for row in raw['rows']:
        for exam,cue in zip(EXAMS,cues):
            stats=reference.run_strategy(row['strategy'],cue,y,r)
            require(stats==row[exam],(row['strategy'],exam))
    for cue,key in zip(cues[1:],('swap_cond','indep_cond')):
        for c in range(3):
            cond=[round(float(np.mean(y[cue==c]==o)),4) for o in range(3)]
            require(cond==raw[key][f'cue_{c}'],key)
    require(len(raw['rows'])==8 and y.shape==(2000,100),'symbolic size')
    return dict(lives=len(y),trials=y.shape[1],verified_groups=24)


def diagnostic(s, views, gain):
    stop=s.onset+CUE
    cutoff=stop+DECIDE
    require(cutoff*HOP < (s.onset+50)*HOP-400, 'decision too late')
    # Index stop+2 ends at +120 ms, including a fully washed-out flux term.
    neutral=views[:,stop+2:s.onset+49]
    require(np.array_equal(neutral[0],neutral[1]) and np.array_equal(neutral[1],neutral[2]),'background leak')
    require(np.array_equal(views[0,:s.onset],views[2,:s.onset]) and
            np.array_equal(views[1,:s.onset],views[2,:s.onset]),'pre-cue leak')
    washed=hear(s.noise[stop*HOP:cutoff*HOP],gain,np.zeros(2*HOP))
    choices=[]
    for v in views:
        reader=DelayedReader()
        for x in v[:stop]:
            reader.observe(x)
        # Same prefix, then intervene at the exact end of the cue.
        erased=copy.deepcopy(reader)
        erased.clear()
        unflushed=copy.deepcopy(reader)
        unflushed.clear()
        late_reset=copy.deepcopy(reader)
        for j,x in enumerate(v[stop:cutoff]):
            reader.observe(x)
            unflushed.observe(x)
            if j==3:
                late_reset.clear()
            late_reset.observe(x)
        for x in washed:
            erased.observe(x)
        choices.append([reader.choose(),unflushed.choose(),erased.choose(),late_reset.choose()])
    return np.array(choices), neutral.shape[1]


def new_pair(name,seed):
    return [(Collector(counterfactual=ghost),Listener(name,seed)) for ghost in (True,False)]


def play_life(seed, life, held, traces):
    gain,history=calibration(seed,life)
    agents=[{n:new_pair(n,seed+life) for n in NAMES} for _ in EXAMS]
    counters=np.zeros((3,len(NAMES),3,3),dtype=int) # trials, hit, any open by outcome
    samples,labels,decisions,series=[],[],[],[]
    checks=0
    for t in range(ROUNDS):
        s=scene(seed,life,t,held=held)
        views=alternatives(s,gain,history)
        history=s.noise[-2*HOP:].copy()
        choice,n=diagnostic(s,views,gain)
        decisions.append(choice)
        checks+=n
        end=s.onset+CUE
        samples.append(views[:,[end-2,end+DECIDE-1]])
        labels.append([s.outcome,*s.identities])
        net=np.empty((3,len(NAMES)))
        for e,c in enumerate(s.identities):
            for j,name in enumerate(NAMES):
                (fixed,agent),(live,real)=agents[e][name]
                before=(fixed.energy,fixed.hits,fixed.opens)
                trace=[] if life==0 and t<6 and name in ('full','one_bit','reflex') else None
                round_step(fixed,agent,views[c],s.release,t*FRAMES*HOP,trace)
                if live.alive:
                    round_step(live,real,views[c],s.release,t*FRAMES*HOP)
                    if live.alive:
                        require((fixed.energy,fixed.opens,fixed.hits)==(live.energy,live.opens,live.hits),'ledger drift')
                net[e,j]=fixed.energy-before[0]
                counters[e,j,s.outcome]+=(1,fixed.hits-before[1],int(fixed.opens>before[2]))
                if trace is not None:
                    traces.append(dict(round=t,exam=EXAMS[e],policy=name,cue=c,outcome=s.outcome,
                        onset_sample=s.onset*HOP,release_sample=s.release,events=trace))
        series.append(net)
    ledger=np.array([[[pair[1][0].energy,pair[1][0].alive,
                       -1 if pair[1][0].death is None else pair[1][0].death,
                       pair[0][0].opens,pair[0][0].blocked,pair[0][0].hits]
                      for pair in group.values()] for group in agents])
    return dict(samples=samples,labels=labels,decisions=decisions,net=series,counters=counters,
                ledger=ledger,checked=checks,gain=gain)


def collect(seed,count,held,out):
    started=perf_counter()
    traces=[]
    rows=[]
    for life in range(count):
        rows.append(play_life(seed,life,held,traces))
        if life==0 or (life+1)%4==0:
            print(f'{life+1}/{count} lives, {perf_counter()-started:.1f} s',flush=True)
    data={k:np.array([row[k] for row in rows]) for k in rows[0]}
    np.savez_compressed(out/'data.npz',**data)
    write(out/'traces.json',traces)
    return data


def balanced(y,guess,k):
    return float(np.mean([np.mean(guess[y==i]==i) for i in range(k)]))


def probes(train,test):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    def arrays(data,col,k):
        x=data['samples'].reshape(-1,3,2,34)[:,:k,col].astype(float)
        labels=data['labels'].reshape(-1,4)[:,0]
        return x,labels
    scores={}
    for kind in ('linear','mlp'):
        for col,task in enumerate(('cue','background')):
            for k in (2,3):
                x,train_labels=arrays(train,col,k)
                z,labels=arrays(test,col,k)
                model=(LogisticRegression(max_iter=500) if kind=='linear' else
                       MLPClassifier(hidden_layer_sizes=(24,),solver='lbfgs',alpha=1.,max_iter=500,random_state=9))
                clf=make_pipeline(StandardScaler(),model)
                # One naturally occurring label per Dev soundscape, never three
                # conflicting labels on a triplicated neutral observation.
                keep=train_labels<k
                clf.fit(x[keep,train_labels[keep]],train_labels[keep])
                p=clf.predict(z.reshape(-1,34)).reshape(-1,k)
                valid=labels<k
                natural=balanced(labels[valid],p[valid,labels[valid]],k)
                scores[f'{kind}_{task}_{k}']=dict(paired=float((p==np.arange(k)).mean()),natural=natural)
    return scores


def aggregate(data):
    net=data['net'].mean(axis=1)
    counts=data['counters'].sum(axis=0)
    info=data['ledger']
    labels=data['labels'].reshape(-1,4)
    table={}
    for j,name in enumerate(NAMES):
        row={}
        for e,exam in enumerate(EXAMS):
            values=net[:,e,j]
            acc=info[:,e,j]
            n=counts[e,j]
            row[exam]=dict(mean=float(values.mean()),q95=np.quantile(values,[.025,.975]).tolist(),
                positive=float((values>0).mean()),survival=float(acc[:,1].mean()),
                opens=float(acc[:,3].mean()/ROUNDS),blocked=float(acc[:,4].mean()/ROUNDS),
                hits=int(acc[:,5].sum()),early=float(n[0,1]/n[0,0]),
                late=float(n[1,1]/n[1,0]),false_open=float(n[2,2]/n[2,0]))
        for a,b,metric in ((0,1,'timing'),(1,2,'food')):
            diffs=net[:,a,j]-net[:,b,j]
            row[metric]=dict(delta=float(diffs.mean()),life_pairs=diffs.tolist())
        table[name]=row
    delayed={}
    d=data['decisions'].reshape(-1,3,4,2)
    for i,mode in enumerate(('intact','memory_only_reset','memory_and_frontend_reset','reset_after_120ms')):
        delayed[mode]=dict(three=float((d[:,:,i,0]==np.arange(3)).mean()),
                           binary=float((d[:,:2,i,1]==np.arange(2)).mean()))
    cond={exam:[[float((labels[labels[:,e+1]==c,0]==y).mean()) for y in range(3)]
                for c in range(3)] for e,exam in enumerate(EXAMS)}
    return dict(lives=len(net),trials=ROUNDS,neutral_triplets=int(data['checked'].sum()),
                conditional=cond,delayed=delayed,table=table)


def verdict(stats):
    table=stats['table']
    gates={}
    for name in NAMES:
        signs={'specialist':'+--','one_bit':'++-','noisy':'+--','full':'+--'}.get(name,'---')
        gates[name]=all(table[name][e]['mean']*(1 if sign=='+' else -1)>0 for e,sign in zip(EXAMS,signs))
    gates['no_reflex_catch']=all(table['reflex'][e]['hits']==0 for e in EXAMS)
    gates['one_bit_invariance']=abs(table['one_bit']['timing']['delta'])<.05
    full=table['full']['clued']
    gates['both_windows']=min(full['early'],full['late'])>.95 and full['false_open']<.02
    gates['remember']=min(stats['delayed']['intact'].values())>.95
    reset=stats['delayed']['memory_and_frontend_reset']
    gates['erase']=abs(reset['three']-1/3)<1e-12 and reset['binary']==.5
    reset=stats['delayed']['reset_after_120ms']
    gates['late_erase']=abs(reset['three']-1/3)<1e-12 and reset['binary']==.5
    for name,values in stats.get('probes',{}).items():
        k=int(name[-1])
        gates[name]=all(x>.95 if 'cue' in name else abs(x-1/k)<=.05 for x in values.values())
    return gates


def run(folder,held):
    sig=signature()
    if held:
        lock=json.loads((folder/'lock.json').read_text(encoding='utf8'))
        require(lock['signature']==sig,'source or protocol changed')
        require(all(digest(folder/'dev'/p)==sha for p,sha in lock['files'].items()),'dev changed')
    out=folder/('sealed' if held else 'dev')
    out.mkdir(parents=True,exist_ok=False)
    check=symbolic()
    data=collect(TEST if held else DEV,32 if held else 4,held,out)
    stats=aggregate(data)
    stats.update(symbolic=check,seed=TEST if held else DEV,signature=sig)
    if held:
        with np.load(folder/'dev/data.npz') as train:
            stats['probes']=probes(train,data)
    stats['gates']=verdict(stats)
    stats['pass']=all(stats['gates'].values())
    require(sig==signature(),'sources changed during run')
    write(out/'results.json',stats)
    print(stats['gates'],stats['delayed'],flush=True)
    if stats['pass']:
        record=dict(signature=sig,files={p.name:digest(p) for p in out.iterdir()})
        write(folder/('complete.json' if held else 'lock.json'),record)
    else:
        raise SystemExit('Failed gates. See results.json.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('dev','sealed'))
    parser.add_argument('--name',default='v1')
    args=parser.parse_args()
    require(args.name.isascii() and args.name.isalnum(),'invalid run name')
    run(HERE/'runs'/args.name,args.stage=='sealed')
