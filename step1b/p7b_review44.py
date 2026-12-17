"""Independent read-only checks on 7B-1 and the single-seed delay probe."""
from pathlib import Path
import csv, json, hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE/'runs'/'pilot7b1'
PROBE=HERE/'runs'/'pilot7b_delay_probe'

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def passes(m,t):
    c=m['clued']
    v=m['swap']
    gains=np.subtract(c['gain'],v['gain'])/1_000_000
    other='late' if t=='early' else 'early'
    return (c['net']>0 and c['survival']>=5 and c['false_open']<=.15 and
            c[t]>=.4 and c[other]<.15 and c[t]-v[t]>=.10 and
            gains.mean()>=.30 and sum(gains>0)>=7)

def control_ok(block,t):
    if block is None:return False
    pair=block['paired']['all']
    if pair['max_score_gap']>=1e-5 or pair['action_disagreements']:return False
    for site in ('coast','local'):
        q=block[site];v=q['gap']
        if q['sham']['changed_actions'] or v[t]<.40 or v['false_open']>.15 or v['net']<=0 or v['survival']<5:
            return False
    return True

def main():
    highs=[[] for _ in range(4)]
    winners=[];tr=[];west_late=[[],[]]
    for r in range(3):
        folder=ROOT/f'r{r}'
        cfg=read(folder/'config.json')
        for f,h in (cfg['files']|read(folder/'exam_config.json')).items():
            path=HERE.parent/'step1a'/f if f=='world.py' else HERE/f
            assert hashlib.sha256(path.read_bytes()).hexdigest()==h
        exams=[]
        for t in [0,40,80,120,160,200,240,256,'confirm']:
            d=read(folder/f'exam_{t}.json')
            assert d['rep']==r and d['confirm']==(t=='confirm')
            assert d['source']==hashlib.sha256((folder/f"g{d['g']:02d}.npz").read_bytes()).hexdigest()
            if t in (256,'confirm'):exams.append(d)
        assert len(list(folder.glob('g*.npz')))==257
        blocks=read(folder/'controls.json')
        for arm,t in [('West','late'),('East','early')]:
            group=arm+'_B3_stop'
            for i in range(8):
                q=[x['groups'][group][site]['seats'][i] for x in exams for site in ('local','coast')]
                m=q[0]['line']
                assert all(x['line']==m for x in q)
                if arm=='West':
                    for j in (0,1):
                        p=q[2+j]['probe']['late']
                        west_late[j].append([p['events'],p['requests'][0],p['hits'][0]])
                block=blocks.get(f'{group}_{i+1}')
                if m['arrival'] and m['local_birth']>240 and all(passes(x,t) for x in q) and control_ok(block,t):
                    assert m==block['line']
                    winners.append((arm,r,i+1))
        opens=[]
        for gen in range(1,257):
            with np.load(folder/f'g{gen:02d}.npz',allow_pickle=False) as f:
                rec=json.loads(f['log'].item())['records']
                for z,cost in enumerate((.35,.55,1.1,2.)):
                    label='West_B'+str(z)
                    v=rec[label]
                    counts=f['counts_'+label].sum(1)
                    sel=counts[v['selected']]
                    if z==0 and gen<=80:opens.append(int(sel[:,1].sum()))
                    for i,(_,op,early,late,empty) in enumerate(sel):
                        if late>=.4*v['events'][1]:
                            solo=(10*(early+late)-cost*op)/400-1
                            highs[z].append([late/v['events'][1],empty/v['events'][2],op/4,solo])
                    for j in map(int,v['incoming']):
                        if j%2:continue
                        slot=(j-8)//6
                        migrant,parent=counts[j],counts[slot]
                        a,b,c,d,_=migrant-parent
                        delta=a/(400*840)
                        alone=(10*(c+d)-cost*b)/400
                        repriced=delta+(cost-(.35,.55,1.1)[z-1])*b/400
                        tr.append([z,delta<=0,delta<=0 and alone>1e-9,delta<=0 and repriced>1e-9,
                                   migrant[3]>=.4*v['events'][1]])
        print('r',r,'W B0 gen1..80 opens / silent gens',sum(opens),opens.count(0))
    print('verified slots',winners)
    assert read(ROOT/'summary.json')['passed_reps']=={a:sorted({r for arm,r,i in winners if arm==a}) for a in ['West','East']}
    print('West confirm local and coast [late opportunities, requests, hits]',np.sum(west_late,axis=1).tolist())
    for z,vals in enumerate(highs):
        print('B',z,'high late seat-generations',len(vals))
        if vals:
            print('  recall, false, opens/life, solo: min/median/max')
            print(np.round(np.percentile(vals,[0,50,100],axis=0),6))
        if z:
            rows=[v[1:] for v in tr if v[0]==z]
            print('  raw arrivals, nonpositive, crowd flip, price flip, >=40%',len(rows),np.sum(rows,axis=0))
    probe=read(PROBE/'summary.json')
    for arm,h in probe['history'].items():
        for snap in h[-3:]:
            g=snap['g']
            for z in [1,2,3]:
                key=490100000+z*10000+g*10
                u=np.array([np.random.default_rng([key,l,1,j]).random() for l in range(4) for j in range(100)])
                info=snap['zones'][str(z)]
                n=[sum(u<.06),sum((u>=.06)&(u<.06+.24))]
                hits=0
                for k,t in zip('EL',n):
                    valid=[v for v in range(8*t+1) if abs(v/(8*t)-info[k])<=.000500001]
                    assert len(valid)==1
                    hits+=valid[0]
                # At most 5.5 additional units per previous hit with actions held fixed.
                upper=info['net']+.0005+hits*5.5/3200
                print(arm,g,z,hits,info['net'],round(upper,6))
    print('Bridge: one onset-locked opening per trial, robust coverage, solo net')
    for z,(early,late,lo,hi,cost) in enumerate(zip([1040]*5,[1040,1240,1440,1640,1840],
                                         [200,210,220,230,240],[680,630,590,560,540],[.2,.45,.85,1.35,2])):
        times=[f for f in range(240,2000,40) if all(lo+25<=r-f<=hi-25 for r in (early,late))]
        print(z,times,(.30 if times else .24)*10-1-cost)
if __name__=='__main__':main()
