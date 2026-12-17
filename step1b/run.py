"""Locked 1B-0 probe. No access to graduation audio."""
from probe import (np,torch,HERE,DEVICE,CAL,TRAIN,DIAG,SWAP,MUT,SIZE,GENERATIONS,LEN,
                   frozen,stream,matched,initial,perturb,state_probe,forward,w)
from selection import evaluate,select,progress
import hashlib
import time
import json
import argparse
import re


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(file,content):
    payload=json.dumps(content,ensure_ascii=False,allow_nan=False,indent=2)
    with file.open('x',encoding='utf8') as fp:
        fp.write(payload+'\n')


def snapshot(folder):
    return {str(f.relative_to(folder)):sha(f) for f in sorted(folder.rglob('*')) if f.is_file()}


def preregister(basepath):
    upstream=HERE.parent/'step1a'
    identity=json.loads((upstream/'runs/v2/complete.json').read_text())
    for path in (upstream/'world.py',w.front.__file__):
        from pathlib import Path
        path=Path(path)
        if sha(path)!=identity['signature'][path.name]:
            raise ValueError(path)
    code=[HERE/x for x in ('probe.py','selection.py','run.py','test_probe.py','PROTOCOL.md')]
    from pathlib import Path
    for mod in ('benchmark_core','models_proto_meta','stage6_training','balanced_frontend'):
        import sys
        code.append(Path(sys.modules[mod].__file__))
    code += [basepath/'20042-M2.pt',basepath/'standardizer.json',upstream/'world.py']
    exam=dict(name='step1b_sealed',seed=610199,life_indices=list(range(32)),rounds=100,
              exams=list(w.EXAMS),held=True,generator_sha256=sha(upstream/'world.py'))
    return dict(files={p.name:sha(p) for p in code},device=str(DEVICE),
                gpu=torch.cuda.get_device_name() if DEVICE.type=='cuda' else None,
                torch=str(torch.__version__),numpy=np.__version__,seeds=[CAL,TRAIN,DIAG,SWAP,MUT],
                graduation_manifest=exam,manifest_hash=hashlib.sha256(
                json.dumps(exam,sort_keys=True,separators=(',',':')).encode()).hexdigest())


def synchronize():
    if DEVICE.type=='cuda':
        torch.cuda.synchronize()


def stage(folder,base,cache,heads,diag,bg,reserve,cal_seconds):
    folder.mkdir()
    parents=[head.copy() for head in heads]
    metrics=[[],[]]
    common_seconds=0.
    accum=[cal_seconds/2,cal_seconds/2]
    for gen in range(GENERATIONS+1):
        if gen not in cache:
            tick=time.perf_counter()
            cache[gen]=stream(base,TRAIN,gen*3,3)
            synchronize()
            common_seconds+=time.perf_counter()-tick
        current=cache[gen]
        for arm in (gen%2,1-gen%2):
            start=time.perf_counter()
            population=perturb(parents[arm],gen) if gen else parents[arm]
            rows=evaluate(population,current)
            chosen=select(rows,reserve)
            winners=population[chosen].copy()
            parents[arm]=winners
            probes=evaluate(winners,diag)
            dz,ds=state_probe(winners,bg)
            elapsed=time.perf_counter()-start
            accum[arm]+=elapsed
            for j,r in enumerate(probes):
                r['latent_distance']=dz[j].tolist()
                r['logit_distance']=ds[j].tolist()
            name=f'P{arm}_{gen:02d}'
            # All candidates, including discarded proposals, are preserved.
            np.save(folder/(name+'.npy'),population,allow_pickle=False)
            write(folder/(name+'.json'),dict(chosen=chosen,train=rows,diagnostic=probes))
            metrics[arm].append(dict(generation=gen,seconds=elapsed,selected=chosen,
                alpha=float(1/(1+np.exp(-winners[0,601]))) if arm else None,
                **progress(rows),winner_net=rows[chosen[0]]['net'],champion=probes[0],
                active_elites=sum(x['requests']>0 for x in probes),
                population_open_mean=float(np.mean([r['opens'] for r in probes])),
                population_logit_delta=float(np.mean(ds[:,-1]))))
        if gen==0:
            if not all(metrics[0][0][k]==metrics[1][0][k] for k in
                       ('selected','champion','winner_net','unique')):
                raise AssertionError('Birth equivalence failed')
        print(folder.name,gen,[(r[-1]['unique'],round(r[-1]['champion']['net'],5),
             r[-1]['champion']['opens'],r[-1]['active_elites']) for r in metrics],flush=True)
    counts=dict(calibration=SIZE*2*LEN,selection=(SIZE+GENERATIONS*5*SIZE)*3*LEN,
                diagnostic=(GENERATIONS+1)*SIZE*4*LEN,
                paired=(GENERATIONS+1)*SIZE*64*w.FRAMES)
    result=dict(arms=metrics,per_arm_frames=counts,per_arm_total=sum(counts.values()),
                active_branch_frames=[0,sum(counts.values())],solves=0,seconds=accum,
                shared_train_encoding_s=common_seconds,
                candidate_fps=[sum(counts.values())/t for t in accum])
    write(folder/'curve.json',result)
    return result


def gate(result):
    tails=[row[-5:] for row in result['arms']]
    collapse=[sum(g['champion']['opens']<=.1 and g['champion']['net']<=-1 for g in row)>=4
              for row in tails]
    energy=[sum(g['champion']['net']>-1 for g in row)>=4 for row in tails]
    signals=[sum(g['nonzero']>0 for g in row)>=4 for row in tails]
    gaps={k:[b['champion'][k]-a['champion'][k] for a,b in zip(*tails)] for k in ('early','late')}
    separated=any(sum(x*sgn>=.05 for x in diffs)>=4 for diffs in gaps.values() for sgn in (1,-1))
    return dict(collapsed=collapse,stable_nonzero=signals,beats_silence=energy,recall_gap=gaps,
                separated=separated,advance=all(signals) and any(energy) and separated and not all(collapse))


def run(out):
    t=time.perf_counter()
    base,path=frozen()
    manifest=preregister(path)
    out.mkdir(parents=True,exist_ok=False)
    write(out/'lock.json',manifest)
    cal=stream(base,CAL,0,2).latent
    diag=stream(base,DIAG,0,4)
    bg=matched(base)
    synchronize()
    prep=time.perf_counter()-t
    tick=time.perf_counter()
    heads=initial(cal)
    elapsed=time.perf_counter()-tick
    cache={}
    pure=stage(out/'pure',base,cache,heads,diag,bg,False,elapsed)
    verdict=gate(pure)
    checks=dict(pure=verdict)
    if any(verdict['collapsed']):
        comparison=stage(out/'reserve',base,cache,heads,diag,bg,True,elapsed)
        checks['reserve']=gate(comparison)
    if manifest!=preregister(path):
        raise RuntimeError('Inputs changed')
    wall=time.perf_counter()-t
    write(out/'summary.json',dict(checks=checks,advance=verdict['advance'],prep_s=prep,
          total_s=wall,probe_fps=2*len(checks)*pure['per_arm_total']/wall,
          shared_encoder_frames=(2+4+3*(GENERATIONS+1))*LEN+64*w.FRAMES))
    write(out/'complete.json',snapshot(out))
    print('Completed',checks,round(wall,1),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',default='pilot1')
    args=parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+',args.name):
        parser.error('Use a local run name')
    run(HERE/'runs'/args.name)
