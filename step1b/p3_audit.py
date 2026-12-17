"""Independently reconstruct all top-8 scores, branch pairing and migration ledgers."""
import argparse
from pathlib import Path
import json
import numpy as np


def audit(path):
    cfg = json.loads((path/'config.json').read_text())
    d = json.loads((path/'pilot3_results.json').read_text())
    fork, finish = cfg['fork'],cfg['finish']
    edges, after, checks = {}, {}, 0
    coast = {f'P{a}': [] for a in range(3)}
    last = {}
    for gen in range(finish+1):
        with np.load(path/f'g{gen:02d}.npz',allow_pickle=False) as f:
            r=json.loads(f['log'].item())['records']
            for k, rec in r.items():
                arm, zone, branch = k.split('_')
                rows=f['counts_'+k]
                b=cfg['zones'][rec['zone']]
                c=round(b['cost']*10000)
                expected=100000*(rows[:,:,4]+rows[:,:,5])-c*rows[:,:,3]-10000*cfg['rounds']
                np.testing.assert_array_equal(expected,rows[:,:,0])
                checks+=rows.shape[0]*rows.shape[1]
                scores=rows[:,:,0].sum(1)
                np.testing.assert_array_equal(scores[rec['top']],np.sort(scores)[-8:][::-1])
                np.testing.assert_allclose(rows[rec['top'][0],:,0].mean()/(10000*cfg['rounds']),
                                              np.round(rec['train']['net'],12))
                if zone=='R0' or gen < 4:
                    ref=arm+'_'+zone+'_off'
                    np.testing.assert_array_equal(f[k],f[ref])
                    np.testing.assert_array_equal(rows,f['counts_'+ref])
                if not gen:
                    np.testing.assert_array_equal(f[k][:,:209],f['P0_'+zone+'_off'])
                prior = k.replace('_stop','_on') if gen==fork+1 else k
                if gen:
                    prev = last[prior]['line']
                    for slot, m in zip(rec['top'], rec['line']):
                        if slot<8:
                            assert m==prev[slot]
                        elif slot in rec['immigrant_slots']:
                            assert m['arrival']==m['id'] and m['local_birth']==-1
                        else:
                            par = prev[(slot-8)//6]
                            assert m['parent']==par['id'] and m['arrival']==par['arrival']
                            assert m['local_birth']==gen
                if rec['immigrant_slots']:
                    src=last[arm+'_R'+str(rec['zone']-1)+'_on']['line']
                    assert [m['parent'] for m in rec['entrants']]==[src[i//2]['id'] for i in range(4)]
                    if gen<=fork:
                        edge=edges.setdefault(k,dict(sent=0,selected=0,strict=0,tied=0,active=0,
                                                      beating_silence=0,live=0,all_scores=[]))
                        sub=rows[rec['immigrant_slots']]
                        if zone == 'R1':
                            coast[arm].extend(sub)
                        edge['sent']+=len(sub)
                        edge['selected']+=rec['selected_immigrants']
                        edge['strict']+=rec['strict']
                        edge['tied']+=rec['tied']
                        edge['active']+=int((sub[:,:,3].sum(1)>0).sum())
                        gain=sub[:,:,0].mean(1)/(10000*cfg['rounds'])
                        edge['beating_silence']+=int((gain>-1).sum())
                        edge['all_scores'].extend(gain.tolist())
                        edge['live']+=int((sub[:,:,1]<0).sum())
                if branch=='stop' and gen==finish and zone!='R0':
                    count=sum(bool(m['arrival']) and m['local_birth']>fork for m in rec['line'])
                    desc=d['exams'][str(gen)].get(k+'_descendant')
                    assert bool(count)==bool(desc)
                    after[k]=dict(local_descendants=count,settled=bool(desc and desc['viability_gate']))
            last=r
    for edge in edges.values():
        scores=edge.pop('all_scores')
        edge.update(best_net=max(scores),median_net=float(np.median(scores)))
    # Exploratory replay: hold requests and timing fixed, change only the debit.
    # This is valid for the feedback-free ghost ledger only.
    prices = {}
    for arm, batch in coast.items():
        trials = np.array(batch)
        hits = trials[:,:,4:6].sum((1,2))
        opens = trials[:,:,3].sum(1)
        costs = []
        for cents in (35,50,75,100,200):
            contribution = 1000*hits-cents*opens
            costs.append(dict(cost=cents/100, above_silence=int((contribution>0).sum()),
                              profitable=int((contribution>100*cfg['rounds']*cfg['lives']).sum())))
        prices[arm] = costs
    result=dict(checked_lives=checks,main_migration=edges,settlement=after,
                exploratory_coast_repricing=prices)
    (path/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    name=p.parse_args().name
    if not name.startswith('pilot3') or not name.replace('_','').isalnum():
        p.error('invalid run name')
    print(json.dumps(audit(Path(__file__).resolve().parent/'runs'/name),indent=2))

