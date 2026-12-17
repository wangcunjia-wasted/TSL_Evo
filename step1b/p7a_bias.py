"""Read-only dev scan on the stopped g256 Pilot 6B population."""
from concurrent.futures import ThreadPoolExecutor
import csv, json, hashlib, time
from pathlib import Path
from statistics import mean
import numpy as np
from p6b_evolve import ROOT, BANDS, submit, frozen, load, scores, fingerprint, file_hash, torch
from p3_core import listen, accounts, metrics
from p6b_tables import sign
from pilot4 import evaluate

OUT=ROOT.parent/'pilot7a'
GRID=sorted(set(range(-160,161))|{s*v for s in (-1,1) for v in (180,200,250,300,400,500)})
KEYS=['early','late','false_open','net','survival','opens','live_hits','live_opens']
SEEDS={'cal':[470000000+i for i in range(3)],'new':[470001000+i for i in range(3)]}
N=8
POLICY=dict(grid_milli=GRID,early_loss_max=.05,late_gain_min=.05,false_max=.15,
            net='strictly improved and positive',survival=5,lives=N,rounds=100,seeds=SEEDS,
            unit='one constant shift in every frame, no access to trial type, solo B3',
            choices=['zero','global_net','global_late','seat_safe','seat_first5','seat_peak'])
def dump(path,obj):
    s=json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)
    if path.exists():
        assert path.read_text(encoding='utf-8')==s, path
    else:path.write_text(s,encoding='utf-8')

def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def viable(x,b):
    return (x['net']>max(0,b['net'])+1e-10 and x['false_open']<=.15 and
            x['early']>=b['early']-.05-1e-10 and x['survival']>=5)
def success(x,b):
    return viable(x,b) and x['late']>=b['late']+.05-1e-10
def choose(curves):
    byid={k:{t['mb']:t for t in rows} for k,rows in curves.items()}
    def order(v):return (-abs(v),-v)
    def gnet(v):return mean(x[v]['net'] for x in byid.values())
    common=max(GRID,key=lambda v:(gnet(v),*order(v)))
    common_late=max(GRID,key=lambda v:(sum(success(x[v],x[0]) for x in byid.values()),gnet(v),*order(v)))
    out={}
    for k,x in byid.items():
        b=x[0]
        safe=[v for v in GRID if viable(x[v],b)]
        gain=[v for v in GRID if x[v]['late']>=b['late']+.05-1e-10]
        pick=lambda vv:max(vv,key=lambda v:(x[v]['late'],x[v]['net'],*order(v)),default=0)
        out[k]=dict(zero=0,global_net=common,global_late=common_late,
                    seat_safe=pick(safe+[0]),seat_first5=max(gain,key=order,default=None),seat_peak=pick(GRID))
    return out

def ledger(score,s,mb):
    fire=score+np.asarray(mb,dtype=np.float32).reshape(-1,1,1)/np.float32(1000)>0
    return accounts(fire,s.outcomes,s.releases,3840,8640,20000,160,640,9600)
def record(raw,s):
    d=metrics(raw,s.outcomes)
    return {k:d[k] for k in KEYS}|dict(early_hits=int(raw[:,4].sum()),late_hits=int(raw[:,5].sum()),
           empty_open=int(raw[:,6].sum()),early_n=int((s.outcomes==0).sum()),
           late_n=int((s.outcomes==1).sum()),empty_n=int((s.outcomes==2).sum()))

def sources(base):
    pop=[]; src={}
    for r in range(3):
        path=ROOT/f'r{r}'
        cfg=json.loads((path/'config.json').read_text())
        assert fingerprint(base)==cfg['base']
        source=file_hash(path/'g256.npz')
        x,_=load(path,256)
        docs=[json.loads((path/n).read_text()) for n in ['exam_256.json','confirmation.json']]
        assert all(d['source']==source for d in docs)
        src[r]=[source,*[file_hash(path/n) for n in ['exam_256.json','confirmation.json']]]
        for a in 'ABCD':
            lab=a+'3_stop'
            group=x[lab]
            seats=[]
            for i,line in enumerate(group.lineage):
                q=[d['groups'][lab]['seats'][i] for d in docs]
                assert all(z['line']==line for z in q)
                seats.append(dict(key=f'{r}{a}{i+1}',rep=r,arm=a,slot=i+1,line=line['id'],
                                  pos=int(all(sign(z)=='+' for z in q))))
            pop.append((r,seats,group.genes))
    assert sum(t['pos'] for _,group,_ in pop for t in group)==16
    return pop,src

@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    base,_=frozen()
    pop,src=sources(base)
    dump(OUT/'protocol.json',dict(settings=POLICY,script=file_hash(Path(__file__)),source=src,
                                  frozen=fingerprint(base),device=str(base.device)))
    curves={}; valid=[]
    with ThreadPoolExecutor(2) as pool:
        for stage in ('cal','new'):
            if stage=='new':
                picks=choose(curves)
                table(OUT/'calibration.csv',[d for rows in curves.values() for d in rows])
                dump(OUT/'locked.json',dict(cal_sha=file_hash(OUT/'calibration.csv'),picks=picks))
                picks=json.loads((OUT/'locked.json').read_text())['picks']
            for rep,key in enumerate(SEEDS[stage]):
                s=listen(base,submit(pool,key,N,BANDS[3],0,100),BANDS[3])
                for r,seats,g in pop:
                    if r!=rep:continue
                    score=scores(g,s.latent).cpu().numpy()
                    assert np.isfinite(score).all()
                    np.testing.assert_array_equal(ledger(score,s,[0]*8),evaluate(g,s))
                    for i,z in enumerate(seats):
                        k=z['key']
                        if stage=='cal':
                            rows=[]
                            for j in range(0,len(GRID),16):
                                shift=GRID[j:j+16]
                                raw=ledger(score[i:i+1],s,shift)
                                rows.extend(dict(**z,mb=v,**record(x,s)) for v,x in zip(shift,raw))
                            curves[k]=rows
                        else:
                            plan=picks[k]
                            vals=sorted(set(plan.values())-{None})
                            dd={v:record(x,s) for v,x in zip(vals,ledger(score[i:i+1],s,vals))}
                            b=dd[0]
                            m={d['mb']:d for d in curves[k]}
                            for pick,v in plan.items():
                                if v is None:continue
                                x=dd[v]
                                ok=success(m[v],m[0])
                                valid.append(dict(**z,pick=pick,mb=v,**x,
                                    **{'delta_'+u:x[u]-b[u] for u in KEYS},
                                    cal_ok=int(ok),new_ok=int(success(x,b)),both=int(ok and success(x,b))))
                    time.sleep(.05)
                print(stage,rep,key,flush=True)
    table(OUT/'confirmation.csv',valid)
    assert sources(base)[1]==src
    print('finished',len(curves),len(valid),flush=True)

if __name__=='__main__':run()
