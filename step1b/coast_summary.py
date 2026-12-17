"""Read only completed, non-smoke runs. Recheck P5 inheritance, score and budget before exporting."""
from pathlib import Path
from collections import Counter
from statistics import mean,median
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE/'runs'
ARMS=('C0','C1','C2')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(x):
    return hashlib.sha256(x).hexdigest()


def head(m):
    return {k:m[k] for k in ('net','survival','early','late','false_open','opens')}


def screens(m):
    return {k:head(m[k]) for k in ('clued','swap','indep')}


def controls(v):
    if not v or v.get('confirmed') is False:
        return None
    p=v['paired']
    return dict(gap=head(v['gap']),normal=head(v['normal']),gated=head(v['gated']),
                full=head(v['all']),sham=head(v['sham']),paired=p,
                clean=bool(v['gap']['net']>0 and v['gap']['survival']>=5
                           and v['sham']['changed_actions']==0 and p['normal']==p['sham']
                           and p['all']['max_score_gap']<1e-5 and p['all']['action_disagreements']==0))


def p4(rep):
    folder=RUN/f'pilot4_g240_r{rep}'
    data=read(folder/'pilot4_results.json')
    ctl=read(folder/'control_results.json')['controls']
    cfg=read(folder/'config.json')
    assert not cfg['smoke'] and cfg['rep']==rep and cfg['finish']==256
    assert len(data['generations'])==257 and len(data['exams'])==5
    def first(label):
        return next((r['gen'] for r in data['generations'] if r['net'][label]>0),None)
    def test(k,m):
        v=controls(ctl.get(k)) if k.endswith('_local') else None
        return dict(**screens(m),ancestry=m['ancestry'],rank=m['rank'],survives=m['survives'],
                    vs_swap=m['vs_swap'],vs_indep=m['vs_indep'],controls=v,
                    settled=bool(m['needs_controls'] and v and v['clean']))
    checkpoints={g:{k:test(k,m) for k,m in t['results'].items() if '_B3_' in k}
                 for g,t in data['exams'].items()}
    local=checkpoints['256'].get('elite_B3_stop_local')
    on,off=first('elite_B3_on'),first('elite_B3_off')
    return dict(rep=rep,first_on=on,first_off=off,lead=off-on if None not in (on,off) else None,
                settled=bool(local and local['settled']),frames=data['frames'],
                post_fork=checkpoints['256'],checkpoints=checkpoints)


def verify_p5(rep,folder,cfg,data):
    assert not cfg['smoke'] and cfg['rep']==rep and cfg['end']==240 and cfg['cap']==36
    assert cfg['rounds']==100 and cfg['train_lives']==4
    for f,h in cfg['files'].items():
        assert digest((HERE/f).read_bytes())==h, f
    source=RUN/f'pilot4_g240_r{rep}'
    assert read(source/'config.json')['frozen']==cfg['base']
    with np.load(source/'g256.npz',allow_pickle=False) as f:
        origin=f['elite_B3_stop']
        assert digest(origin.tobytes())==cfg['founder_digest']
        assert cfg['founders']==json.loads(f['log'].item())['records']['elite_B3_stop']['line']
    assert origin.shape==(8,1089)
    before={a:origin for a in ARMS}
    for g in range(1,241):
        seed=210000000+100000*rep+g
        # Regenerate every mutation; no network, CUDA, audio or simulation.
        z=np.random.default_rng(seed+1000).standard_normal((8,3,1089)).astype('float32')
        scales=np.full(1089,.035,np.float32)
        scales[208]=.04
        scales[209:273]=.08
        z*=scales
        z*=np.array([.3,1,2.5],np.float32)[None,:,None]
        order=np.random.default_rng(seed+2000).permutation(8)
        tie=np.random.default_rng(seed+3000).permutation(56)
        with np.load(folder/f'g{g:02d}.npz',allow_pickle=False) as f:
            records=json.loads(f['log'].item())['records']
            for a in ARMS:
                rec=records[a]
                assert rec['update_order']==order.tolist() and rec['frames']==3584000
                scores=f['counts_'+a]
                assert scores.shape==(56,4,5)
                if a=='C0':
                    np.testing.assert_array_equal(scores[:,:,0],840*(10*(scores[:,:,2]+scores[:,:,3])
                                                                    -2*scores[:,:,1]-100))
                score=scores[:,:,0].sum(1)
                new=f[a]
                assert new.shape==origin.shape and np.isfinite(new).all()
                for i,idx in enumerate(rec['selected']):
                    best=max([i]+list(range(8+6*i,14+6*i)),key=lambda j:(score[j],j==i,-tie[j]))
                    assert idx==best
                    expected=before[a][i]
                    if idx!=i:
                        delta=z[i,((idx-8)%6)//2]
                        expected=np.clip(expected+(delta if idx%2==0 else -delta),-5,5)
                    assert np.array_equal(expected,new[i]), (rep,g,a,i)
                before[a]=new
                assert abs(np.mean(rec['post_net'])/84000-rec['net'])<1e-10
                assert rec['lived']==int((np.array(rec['live_deaths'])<0).sum())
    assert all(data['budget'][a]['frames']==860160000 for a in ARMS)
    assert len(data['history'])==240 and set(data['exams'])=={str(g) for g in range(0,241,40)}
    r=data['exams']['0']['groups']
    assert r['C0']['seats']==r['C1']['seats']==r['C2']['seats']
    for g,x in data['exams'].items():
        assert x['seed']==210004000+100000*rep+int(g)
        assert len(x['groups']['C2']['seats'])==8
    assert data['confirmation']['seed']==210005240+100000*rep


def reduce_exam(v):
    seats=[dict(**screens(x),role=x['role'],paired=x['paired'],id=x['id']) for x in v['seats']]
    pond=v['pond']
    if 'focal_live' in pond:
        pond=dict(live_seats=pond['focal_live'],alive=sum(pond['focal_live']),
                  ghost_mean=mean(pond['focal_net']),ghost_seats=pond['focal_net'])
    return dict(roles=dict(Counter(x['role'] for x in seats)),best_late=v['best_late']+1,
                best_net=v['best_net']+1,seats=seats,pond=pond,inversion=v.get('inversion'),
                late_pass=[i+1 for i,x in enumerate(seats) if x['paired']['late_capable']],
                solo_alive=sum(x['clued']['survival'] for x in seats),
                means={k:mean(x['clued'][k] for x in seats) for k in head(seats[0]['clued'])},
                max_late=max(x['clued']['late'] for x in seats))


def p5(rep):
    path=RUN/f'pilot5_r{rep}'
    data=read(path/'pilot5_results.json')
    cfg=read(path/'config.json')
    verify_p5(rep,path,cfg,data)
    arms={}
    for a in ARMS:
        checkpoints={g:reduce_exam(m['groups'][a]) for g,m in data['exams'].items()}
        screen=checkpoints['240']
        confirm=reduce_exam(data['confirmation']['groups'][a])
        validated=[]
        checks={}
        for i in screen['late_pass']:
            raw=data['controls'][f'{a}_{i-1}']
            assert raw['confirmed']==(i in confirm['late_pass'])
            check=controls(raw)
            if check and check['clean'] and raw['gap_ok']:
                validated.append(i)
            checks[i]=check
        assert all(u['id']==v['id'] for u,v in zip(screen['seats'],confirm['seats']))
        first=next((g for g in range(0,241,40) if checkpoints[str(g)]['late_pass']),None)
        hist=[row['groups'][a] for row in data['history']]
        arms[a]=dict(budget=data['budget'][a],checkpoints=checkpoints,confirm=confirm,
                first_observed=first,controls=checks,validated=validated,
                new_late=[i for i in validated if i not in checkpoints['0']['late_pass']],
                dual=[i for i in validated if all(t['seats'][i-1]['role']=='dual'
                                                 for t in [screen,confirm])],
                training_40=[dict(end=g,mean_net=mean(x[0] for x in hist[g-40:g]),
                                  alive_fraction=mean(x[1] for x in hist[g-40:g])/32,
                                  hits_late=sum(x[3] for x in hist[g-40:g]))
                             for g in range(40,241,40)])
    return dict(rep=rep,source_sha256=cfg['founder_digest'],groups=arms)


def main():
    d4=[p4(r) for r in range(3)]
    d5=[p5(r) for r in range(3)]
    assert len({d['source_sha256'] for d in d5})==3
    summary=dict(p4=d4,p5=d5,settled=sum(x['settled'] for x in d4),
                 additional_frozen_frames_per_rep=7*4*16000*240,arms={})
    for a in ARMS:
        rows=[x['groups'][a] for x in d5]
        summary['arms'][a]=dict(n_new_late=sum(bool(r['new_late']) for r in rows),
             n_dual=sum(bool(r['dual']) for r in rows),
             median_confirm_max_late=median(r['confirm']['max_late'] for r in rows),
             median_confirm_mean_net=median(r['confirm']['means']['net'] for r in rows))
    target=RUN/'pilot5_summary.json'
    temp=target.with_suffix('.writing')
    temp.write_text(json.dumps(summary,allow_nan=False,ensure_ascii=False,indent=2),encoding='utf8')
    temp.replace(target)
    print('settled',summary['settled'],summary['arms'])


if __name__=='__main__':
    main()
