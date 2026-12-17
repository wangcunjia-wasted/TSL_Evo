"""Verify the probe archive and reduce saved replay records without reselection."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence(rows):
    bodies=[life for r in rows for life in r['lives']]
    hits=sum(b['early_hits']+b['late_hits'] for b in bodies)
    opens=sum(b['opens'] for b in bodies)
    commands=sum(b['requested'] for b in bodies)
    rejected=sum(b['rejected'] for b in bodies)
    if commands!=opens+rejected:
        raise ValueError('Ledger mismatch')
    for b in bodies:
        amount=10*(b['early_hits']+b['late_hits'])-4.5*b['opens']-100
        if abs(b['net']-amount/100)>1e-10 or (b['death'] is None)!=bool(b['alive']):
            raise ValueError('Broken energy accounting')
    return dict(n_candidates=len(rows),life_count=len(bodies),active=sum(r['requests']>0 for r in rows),
          above_idle=sum(r['net']>-1 for r in rows),positive_lives=sum(b['net']>0 for b in bodies),
          alive=sum(b['alive'] for b in bodies),viable=sum(b['alive'] and b['net']>0 for b in bodies),
          commands=commands,opens=opens,rejected=rejected,rejection=rejected/commands if commands else None,
          hits=hits,early=sum(b['early_hits'] for b in bodies),late=sum(b['late_hits'] for b in bodies),
          precision=hits/opens if opens else None,net=float(np.mean([b['net'] for b in bodies])),
          max_avg=max(r['net'] for r in rows),mean_opens_per_life=opens/len(bodies))


def analyze(run):
    root=ROOT/'runs'/run
    complete=read(root/'complete.json')
    for f,h in complete.items():
        if sha(root/f)!=h:
            raise ValueError(f)
    lock=read(root/'lock.json')
    assert lock['manifest_hash']==hashlib.sha256(json.dumps(lock['graduation_manifest'],
                            sort_keys=True,separators=(',',':')).encode()).hexdigest()
    result=dict(verified_files=len(complete),**read(root/'summary.json'),arms={})
    for track in result['checks']:
        folder=root/track
        curves=read(folder/'curve.json')
        for i,arm in enumerate(curves['arms']):
            label=track+f'_P{i}'
            records=[read(folder/f'P{i}_{g:02d}.json') for g in range(len(arm))]
            deltas=[v for c in arm for v in c['deltas']]
            champions=[c['champion'] for c in arm]
            first_zero=next((c['generation'] for c in arm if c['active_elites']==0),None)
            active=[r for r in records[-1]['diagnostic'] if r['requests']>0]
            for j,(m,rec) in enumerate(zip(arm,records)):
                assert m['champion']==rec['diagnostic'][0]
                assert m['selected']==rec['chosen']
                assert rec['train'][rec['chosen'][0]]['net']==max(v['net'] for v in rec['train'])
                x=np.load(folder/f'P{i}_{j:02d}.npy',allow_pickle=False)
                if j:
                    np.testing.assert_array_equal(x[:8],parent)
                parent=x[rec['chosen']]
                assert len(x)==len(rec['train']) and x.shape[1]==(209,602)[i]
            result['arms'][label]=dict(
                frames=curves['per_arm_frames'],fps=curves['candidate_fps'][i],seconds=curves['seconds'][i],
                branch_frames=curves['active_branch_frames'][i],
                first_all_silent=first_zero,zero_diff_generations=[c['generation'] for c in arm[1:] if c['nonzero']==0],
                delta_count=len(deltas),delta_quantiles=np.quantile(deltas,[0,.25,.5,.75,1]).tolist(),
                improvements=sum(x>0 for x in deltas),ties=sum(x==0 for x in deltas),
                train=evidence([r for rec in records for r in rec['train']]),
                diag_start=evidence(records[0]['diagnostic']),diag_final=evidence(records[-1]['diagnostic']),
                active_final=evidence(active) if active else None,champion_final=champions[-1],
                champion_tail=evidence(champions[-5:]),
                trajectory=[dict(gen=m['generation'],unique=m['unique'],active=m['active_elites'],
                    alpha=m['alpha'],train=m['winner_net'],diag=m['champion']['net'],
                    requests=m['champion']['requests'],opens=m['champion']['opens'],
                    late=m['champion']['late'],focus=m['champion']['late_focus'],
                    state=m['champion']['latent_distance'],logit=m['champion']['logit_distance'])
                    for m in arm])
    return result


if __name__=='__main__':
    name=sys.argv[1] if len(sys.argv)>1 else 'pilot1'
    if not name.isalnum():
        raise ValueError(name)
    obj=analyze(name)
    (ROOT/f'{name}_results.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(obj['checks'])
    for k,row in obj['arms'].items():
        print(k,row['diag_final'],row['train'])
