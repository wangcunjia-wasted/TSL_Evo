"""Read-only counterfactual check of the proposed sharing rule on archived P4 lives."""
from pilot4 import (HERE, frozen, fingerprint, json, load, ThreadPoolExecutor, submit,
                    key, BANDS, evaluate, np)
from p3_core import listen
from math import comb


def check(rep=0):
    path=HERE/'runs'/f'pilot4_g240_r{rep}'
    base,_=frozen()
    cfg=json.loads((path/'config.json').read_text())
    assert fingerprint(base)==cfg['frozen']
    state,_=load(path,256)
    with ThreadPoolExecutor(4) as pool:
        s=listen(base,submit(pool,key(rep,6,3,256),8,BANDS[3]),BANDS[3])
    rows,f=evaluate(state['elite_B3_stop'].genes,s,True)
    for k in ('elite_B3_stop','elite_B3_stop_local'):
        record=json.loads((path/'exam_256.json').read_text())['results'].get(k)
        if record is None: continue
        idx=record['rank']-1
        d=record['clued']
        assert d['gain']==rows[idx,:,0].tolist()
        assert d['death']==rows[idx,:,1].tolist()
    hits=np.zeros((8,8,100),np.int64)
    opens=np.zeros_like(hits)
    trials=[]
    for life in range(8):
        last=np.full(8,-9600)
        events=[]
        for j in range(100):
            events.append(('met',None))
            rel=s.releases[life,j]
            for i in range(160):
                t=640*(160*j+i+1)
                if 0<rel<=640*(i+1):
                    dt=640*160*j+rel-last
                    h=(dt>=3840)&(dt<=8640)
                    hits[:,life,j]=h
                    events.append(('food',h))
                    rel=-1
                fire=f[:,life,160*j+i]&(t-last>=9600)
                if fire.any():
                    events.append(('fire',fire))
                    last[fire]=t
                    opens[:,life,j]+=fire
        trials.append(events)
    np.testing.assert_array_equal(hits.sum(2),rows[:,:,4:6].sum(2))
    np.testing.assert_array_equal(opens.sum(2),rows[:,:,3])
    k=hits.sum(0)
    print('outcomes',np.bincount(s.outcomes.ravel()),'k early',np.bincount(k[s.outcomes==0],minlength=9),'k late',np.bincount(k[s.outcomes==1],minlength=9))
    print('mean number opens per round',opens.mean(), 'solo nets',rows[:,:,0].mean(1)/1e6,'solo alive',(rows[:,:,1]<0).sum())
    # 840 is divisible by 1..8. Dead seats never dilute the live share.
    for e in (32,36,40,80):
        reward=np.minimum(10,e/np.maximum(k,1))
        net=(hits*reward-2*opens-1).mean((1,2))
        live=[]
        full=[]
        for life,events in enumerate(trials):
            cash=np.full(8,20*840)
            for kind,v in events:
                if kind=='met':cash[cash>0]-=840
                if kind=='fire':cash[v&(cash>0)]-=1680
                if kind=='food':
                    gets=v&(cash>0)
                    if gets.any():cash[gets]+=min(8400,840*e//int(gets.sum()))
            live.append(sum(cash>0))
            full.append(sum(cash>20*840))
        if e==80:
            np.testing.assert_array_equal(live,(rows[:,:,1]<0).sum(0))
        print(e, 'mean & min & max',net.mean(),net.min(),net.max(), 'survival by life',live,'alive',sum(live),'profitable',sum(full))
    for m in (8,7,4):
        r=sum(comb(m-1,i)*.85**i*.15**(m-1-i)*min(10,36/(1+i)) for i in range(m))
        print('iid',m,r,.25*.85*(r-2)-1-.036)
    print('max pure early solo: ',(s.outcomes==0).mean()*8-1)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--rep',type=int,choices=range(10),default=0)
    check(ap.parse_args().rep)
