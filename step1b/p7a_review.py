"""Reproduce threshold aggregates and exact, fixed-occupancy ecological checks."""
from pathlib import Path
import csv,json,math,hashlib
from collections import defaultdict
from statistics import mean
ROOT=Path(__file__).resolve().parent/'runs'/'pilot7a'

def blind(e,l,c=2.):
    # Knows onset, priors and early release absence. No tone identity or future.
    return -1+max(0,10*e-c)+max(0,10*l-c*(1-e))

def alive(probs,reward=10):
    # Ideal solitary specialist, starts with 20. Charge 1, then 2 if opening, then pay.
    # For reward=9 holds the number of co-recipients fixed at four (not a live pond).
    state={20:1.}
    for p in probs:
        nxt=defaultdict(float)
        for energy,w in state.items():
            if energy>1:nxt[energy-1]+=w*(1-p)
            if energy>3:nxt[energy-3+reward]+=w*p
        state=nxt
    return sum(state.values())

def season(n,reward=10):
    seq=([.06]*n+[.24]*n)*(1+100//(2*n))
    return [alive(seq[i:i+100],reward) for i in range(2*n)]

def audit():
    def rows(name):
        with (ROOT/(name+'.csv')).open(encoding='utf-8-sig') as f:
            return [{k:v if k in ['key','arm','pick','line'] else float(v) for k,v in t.items()} for t in csv.DictReader(f)]
    lock=json.loads((ROOT/'locked.json').read_text())
    assert lock['cal_sha']==hashlib.sha256((ROOT/'calibration.csv').read_bytes()).hexdigest()
    cal=defaultdict(dict)
    for t in rows('calibration'):
        cal[t['key']][int(t['mb'])]=t
    new=rows('confirmation')
    v={(t['key'],t['pick']):t for t in new}
    assert set(v)=={(k,m) for k,p in lock['picks'].items() for m,z in p.items() if z is not None}
    assert len(cal)==96 and len(v)==len(new)
    for t in new:
        k=t['key']
        assert lock['picks'][k][t['pick']]==t['mb']
        for u in ('late','early','net','false_open','survival'):
            assert math.isclose(t[u]-v[k,'zero'][u],t['delta_'+u],abs_tol=1e-12)
        assert math.isclose(t['net'],(10*(t['early_hits']+t['late_hits'])-2*t['opens']*8)/800-1,abs_tol=1e-9)
    out=[]
    for tag in [1,0,None]:
        keys=[k for k,d in cal.items() if tag is None or d[0]['pos']==tag]
        reach=[]
        for k in keys:
            d=cal[k]; b=d[0]
            assert len(d)==333
            for x in d.values():
                assert math.isclose(x['net'],(10*(x['early_hits']+x['late_hits'])-2*x['opens']*8)/800-1,abs_tol=1e-9)
                assert math.isclose(x['late'],x['late_hits']/x['late_n'])
                assert math.isclose(x['false_open'],x['empty_open']/x['empty_n'])
            cand=[x for x in d.values() if x['late']-b['late']>=.05-1e-10]
            if cand:
                assert min(abs(x['mb']) for x in cand)==abs(lock['picks'][k]['seat_first5'])
                reach.append(k)
            else:assert lock['picks'][k]['seat_first5'] is None
        large=[x for k in keys for x in cal[k].values() if x['late']-cal[k][0]['late']>=.05-1e-10]
        print(tag,len(keys),len(reach),'min false',min(x['false_open'] for x in large),
              'best net',max(x['net'] for x in large),'safe late',max(x['late'] for k in keys for x in cal[k].values() if x['false_open']<=.15))
        for subset,picks in [(keys,['zero','global_net','global_late','seat_safe','seat_peak']),(reach,['zero','seat_first5'])]:
            for pick in picks:
                d=[v[k,pick] for k in subset]
                out.append(dict(group={1:'positive',0:'others',None:'all'}[tag],subset='full' if subset==keys else 'reachable',
                          pick=pick,n=len(d),alive=int(sum(x['survival'] for x in d)),both=int(sum(x['both'] for x in d)),
                          **{u:mean(x[u] for x in d) for u in ('mb','net','late','early','false_open','opens','delta_late','delta_net')}))
    with (ROOT/'paired_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    assert sum(x['both'] for x in new)==0

def ecology():
    assert abs(blind(.1,.35)-.7)<1e-10 and abs(blind(.25,.25)-.5)<1e-10
    assert alive([0.]*100)==0 and alive([1.]*100)==1
    assert alive([0.]*17+[1.])==0 and alive([0.]*16+[1.])==1
    for e,l in [(.25,.25),(.35,.10),(.10,.35),(.40,.10),(.10,.40),(.24,.06),(.06,.24),(.15,.15),(.08,.26),(.17,.17)]:
        print(e,l,'blind',*[round(blind(e,l,c),4) for c in [.35,.55,1.1,2.]])
    for p in [.06,.10,.125,.15,.17,.24,.25,.30]:
        print('p',p,'solo',round(alive([p]*100),5),'fixed4',round(alive([p]*100,9),5))
    for n in [5,10,25,50]:
        a=season(n)
        print('season',n,'min,avg,max',*[round(t,5) for t in (min(a),mean(a),max(a))],'lean-first',a[0],'rich-first',a[n])
if __name__=='__main__':
    audit()
    ecology()
