"""Read-only development exams after selection. No diagnostics enter a population."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import argparse
import json
import time
from pilot3 import (load, tag, fingerprint, atomic_text, frozen, HERE, seed, w,
                    np, torch, submit, listen, evaluate, metrics, ZONES, WIDTH)
from p3_core import EXAM, TRANSFER, forward
from pilot2 import lerp_biome


def dissect(fires, s, rows):
    """Partition losses once per food. A late second opening can overwrite a valid one."""
    stats = [Counter() for _ in range(3)]
    live = [Counter() for _ in range(3)]
    hist = [Counter() for _ in range(3)]
    warm, end = s.biome.warm_ms*w.MS, s.biome.end_ms*w.MS
    for l, life in enumerate(fires):
        last = -w.READY
        death = int(rows[l,1])
        for j, local in enumerate(life.reshape(-1,w.FRAMES)):
            kind = int(s.outcomes[l,j])
            start = j*w.HOP*w.FRAMES
            arrival = start+int(s.releases[l,j])
            left, right = arrival-end, arrival-warm
            count = Counter(rounds=1)
            valid = False
            last_before = last
            for idx in np.flatnonzero(local):
                t = start+int(idx+1)*w.HOP
                count['requested'] += 1
                if kind < 2:
                    bucket = ('before' if t < left else 'inside' if t <= right else
                              'too_late' if t < arrival else 'response')
                    count[bucket] += 1
                if t-last < w.READY:
                    count['rejected'] += 1
                    continue
                count['opened'] += 1
                last = t
                hist[kind][int(idx+1-s.onsets[l,j])*40] += 1
                if kind < 2 and t < arrival:
                    last_before = t
                    valid |= left <= t <= right
            if kind < 2:
                outcome = ('hit' if left <= last_before <= right else
                           'no_request' if not count['inside'] else
                           'overwritten' if valid else 'premature')
                count[outcome] = 1
            elif count['opened']:
                count['false_open'] = 1
            stats[kind].update(count)
            if death < 0 or death > start+w.HOP*w.FRAMES:
                live[kind].update(count)
    def finish(d, i):
        result = {k:d[k] for k in ('rounds','requested','opened','rejected')}
        if i < 2:
            categories = ('hit','no_request','overwritten','premature')
            assert sum(d[k] for k in categories) == d['rounds']
            for k in (*categories,'before','inside','too_late','response'):
                result[k] = d[k]
            for k in categories:
                result[k+'_rate'] = d[k]/d['rounds'] if d['rounds'] else None
        else:
            result['false_open'] = d['false_open']
        return result
    out = {}
    for i, label in enumerate(('early','late','empty')):
        if stats[i]['hit' if i<2 else 'false_open'] != rows[:,4+i].sum():
            raise AssertionError('ledger and request trace disagree')
        out[label] = finish(stats[i],i)
        out[label]['fully_observed_live_rounds'] = finish(live[i],i)
        out[label]['opened_ms_from_onset'] = dict(sorted(hist[i].items()))
    assert sum(q['opened'] for q in stats)==rows[:,3].sum()
    return out


def representative(pop, fork):
    return next((i for i,m in enumerate(pop.lineage)
                 if m['arrival'] and m['local_birth'] > fork), None)


def subjects(state, zone, g, fork):
    out = {}
    for key, pop in state.items():
        if f'_R{zone}_' not in key:
            continue
        out[key] = (pop,0)
        if g > fork and key.endswith('_stop'):
            rank = representative(pop, fork)
            if rank is not None:
                out[key+'_descendant'] = (pop,rank)
    return out


def exam_zone(subject, exams):
    results = {}
    for k,(pop,rank) in subject.items():
        g = pop.genes[rank:rank+1]
        obj = dict(rank=rank+1, lineage=pop.lineage[rank])
        for name, s in zip(w.EXAMS,exams):
            rows, f = evaluate(g,s,True)
            obj[name] = metrics(rows[0],s.outcomes)
            obj[name]['per_life'] = rows[0].tolist()
            if name == 'clued':
                obj['actions'] = dissect(f[0],s,rows[0])
        obj['clued_swap'] = obj['clued']['net']-obj['swap']['net']
        obj['swap_indep'] = obj['swap']['net']-obj['indep']['net']
        obj['viability_gate'] = obj['clued']['net']>0 and obj['clued']['survival']>len(exams[0].outcomes)/2
        if g.shape[1] == 609:
            a = 1/(1+np.exp(-g[0,601:].astype(float)))
            obj['alpha'] = a.tolist()
            mean = np.exp(np.log(a).mean())
            tied = g.copy()
            tied[:,601:] = np.log(mean/(1-mean))
            s = exams[0]
            rows, f = evaluate(tied,s,True)
            obj['tied'] = metrics(rows[0],s.outcomes)
            obj['tied']['alpha'] = float(mean)
            obj['tied']['actions'] = dissect(f[0],s,rows[0])
        results[k] = obj
    return results


def transfers(base, pool, rep, zone, state, fork, count, rounds):
    """Same release trace for cost/window. Rerender when delay changes."""
    source,target = ZONES[zone:zone+2]
    key = seed(rep, TRANSFER, zone, fork)
    def sound(b):
        return listen(base,submit(pool,key,count,b,0,rounds),b)
    origin = sound(source)
    output = {}
    for frac in (0,.25,.5,.75,1):
        b = lerp_biome(source,target,frac,'transfer')
        changed = sound(b) if (b.early_s,b.late_s)!=(source.early_s,source.late_s) else origin
        if not (np.array_equal(origin.onsets,changed.onsets) and np.array_equal(origin.outcomes,changed.outcomes)):
            raise AssertionError('unpaired transfer')
        options = dict(cost=replace(origin,biome=replace(source,cost=b.cost)),
                       window=replace(origin,biome=replace(source,warm_ms=b.warm_ms,end_ms=b.end_ms)),
                       delay=replace(changed,biome=replace(source,early_s=b.early_s,late_s=b.late_s)),
                       all=replace(changed,biome=b))
        for arm in range(3):
            name = tag(arm,zone,'on')
            pop = state[name]
            for mode,s in options.items():
                res = evaluate(pop.genes[:2],s)
                for i,row in enumerate(res):
                    output.setdefault(name+f'_rank{i+1}',{}).setdefault(mode,[]).append(
                        dict(frac=frac,**metrics(row,s.outcomes)))
    return output


def files(path):
    cfg = json.loads((path/'config.json').read_text())
    return cfg, [load(path,g,True) for g in range(cfg['finish']+1)]


def audit_budget(cfg, logs):
    fork = cfg['fork']
    groups = {}
    for g, log in enumerate(logs):
        rec = log['records']
        if len(rec) != (24 if g <= fork else 36):
            raise ValueError('missing populations')
        for k,r in rec.items():
            expected = cfg['rounds']*w.FRAMES*cfg['lives']*(56 if g else 8)
            assert r['frames']==expected and r['gen']==g
            assert r['seed']==seed(cfg['rep'],1,r['zone'],g)
            assert len(r['immigrant_slots'])==(4 if g and g%4==0 and r['path']=='on' and r['zone'] else 0)
            sums = groups.setdefault(k,Counter())
            for item in ('frames','branch_frames','strict','tied','selected_immigrants',
                         'local_born_selected','bound_count','alpha_count','seconds'):
                sums[item]+=r[item]
            sums['arrivals']+=len(r['immigrant_slots'])
            if g<=fork:
                sums['main_frames']+=r['frames']
                sums['main_strict']+=r['strict']
                sums['main_tied']+=r['tied']
                sums['main_arrivals']+=len(r['immigrant_slots'])
            else:
                sums['extension_frames']+=r['frames']
    return groups


def diagnose(path):
    cfg, logs = files(path)
    base, _ = frozen()
    assert fingerprint(base)==cfg['frozen_sha256']
    fork, finish, rep = cfg['fork'],cfg['finish'],cfg['rep']
    count, rounds = (2 if cfg['smoke'] else 8),cfg['rounds']
    summary = dict(budget=audit_budget(cfg,logs), train_seconds=sum(x['seconds'] for x in logs),
                   calibration_frames=4*2*rounds*160, exams={},transfers={},
                   ledger_fields=['gain_x10000','death_sample_or_minus1','requests','opens',
                                  'early','late','empty_rounds_opened','live_opens','live_hits'])
    costs = Counter()
    with ThreadPoolExecutor(4) as pool:
        for g in (fork,finish):
            state,_=load(path,g)
            exam = summary['exams'][str(g)] = {}
            for z,b in enumerate(ZONES):
                file = path/f'exam_g{g}_r{z}.json'
                if not file.exists():
                    t=time.perf_counter()
                    jobs=[submit(pool,seed(rep,EXAM,z,g),count,b,i,rounds) for i in range(3)]
                    exams=[listen(base,j,b) for j in jobs]
                    subjects_here=subjects(state,z,g,fork)
                    obj = exam_zone(subjects_here,exams)
                    atomic_text(file,dict(results=obj,seconds=time.perf_counter()-t))
                doc=json.loads(file.read_text())
                costs['seconds']+=doc['seconds']
                for k in doc['results']:
                    costs['frames']+=(3+int(k.startswith('P2')))*rounds*w.FRAMES*count
                    if not k.startswith('P0'):
                        costs['branch_frames']+=(3+int(k.startswith('P2')))*rounds*w.FRAMES*count
                exam.update(doc['results'])
                print(g,z,'clued: ',{k:round(v['clued']['net'],3) for k,v in doc['results'].items()},flush=True)
        state,_=load(path,fork)
        for z in range(3):
            f=path/f'transfer_r{z}.json'
            if not f.exists():
                t=time.perf_counter()
                obj=transfers(base,pool,rep,z,state,fork,count,rounds)
                atomic_text(f,dict(results=obj,seconds=time.perf_counter()-t))
            doc=json.loads(f.read_text())
            summary['transfers'].update(doc['results'])
            costs['seconds']+=doc['seconds']
            costs['frames']+=6*20*count*rounds*w.FRAMES
            costs['branch_frames']+=4*20*count*rounds*w.FRAMES
            print('transfer',z,flush=True)
    summary['diagnostics']=costs
    atomic_text(path/'pilot3_results.json',summary)
    return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    name=ap.parse_args().name
    if not name.startswith('pilot3') or not name.replace('_','').isalnum():
        ap.error('invalid run name')
    diagnose(HERE/'runs'/name)

