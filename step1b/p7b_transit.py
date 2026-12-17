"""Post-hoc accounting of unmutated transfer candidates, never used for selection."""
import json,csv
from collections import defaultdict
from statistics import mean
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent/'runs'/'pilot7b1'
COST=(.35,.55,1.1,2.)
def save(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def inspect(rep,folder):
    migrants=[];zonal=[]
    for g in range(1,257):
        with np.load(folder/f'g{g:02d}.npz',allow_pickle=False) as f:
            rec=json.loads(f['log'].item())['records']
            for k,v in rec.items():
                arm,lab=k.split('_B')
                z=int(lab[0])
                if len(lab)!=1:continue
                a=f['counts_'+k].sum(1)
                sel=v['selected']
                events=v['events']
                target=3 if arm=='West' else 2
                amounts=a[sel]
                solo=(amounts[:,2:4].sum(1)*10-amounts[:,1]*COST[z])/400-1
                zonal.append(dict(rep=rep,arm=arm,zone=z,g=g,early=v['hits'][0],late=v['hits'][1],
                         early_n=events[0],late_n=events[1],opens=int(amounts[:,1].sum()),
                         alive=v['alive'],net=v['net'],solo=float(solo.mean()),best_solo=float(solo.max()),
                         max_early=float(amounts[:,2].max()/events[0]),max_late=float(amounts[:,3].max()/events[1]),
                         max_late_hits=int(amounts[:,3].max()),founders=v['founder_count']))
                if not v['incoming']:continue
                for j in sorted(int(c) for c in v['incoming'] if int(c)%2==0):
                    slot=(j-8)//6
                    assert (j-8)%6==0
                    p=a[j];r=a[slot]
                    delta=(p[0]-r[0])/(840*400)
                    solo_diff=(10*(sum(p[2:4])-sum(r[2:4]))-COST[z]*(p[1]-r[1]))/400
                    old_price=delta+(COST[z]-COST[z-1])*(p[1]-r[1])/400
                    win=int(sel[slot]==j)
                    assert not win or delta>0
                    migrants.append(dict(rep=rep,arm=arm,zone=z,g=g,slot=slot+1,donor=v['incoming'][str(j)],
                           early=int(p[2]),late=int(p[3]),early_n=events[0],late_n=events[1],
                           opens=int(p[1]),empty=int(p[4]),empty_n=events[2],target_hits=int(p[target]),
                           target_n=events[target-2],target_recall=p[target]/events[target-2],
                           target_net=p[0]/(840*400),delta=delta,solo_delta=solo_diff,old_price_delta=old_price,
                           nonpositive=int(delta<=0),price_flip=int(delta<=0 and old_price>1e-9),
                           crowd_flip=int(delta<=0 and solo_diff>1e-9),won=win,pair_won=int(sel[slot] in (j,j+1))))
    assert len(migrants)==3*3*2*64
    save(folder/'transfers.csv',migrants)
    save(folder/'zones.csv',zonal)
    return zonal,migrants

def group(rows):
    d=defaultdict(list)
    for x in rows:d[x['arm'],x['zone']].append(x)
    return d

def main():
    zones=[];transit=[]
    for r in range(3):
        z,m=inspect(r,ROOT/f'r{r}')
        zones.extend(z)
        transit.extend(m)
    summaries=[]
    for (a,z),xs in group(zones).items():
        period=[x for x in xs if 201<=x['g']<=240]
        d=dict(arm=a,zone=z)
        for kind in ('early','late'):
            d[kind]=sum(x[kind] for x in period)/(8*sum(x[kind+'_n'] for x in period))
            d['best_'+kind]=max(x['max_'+kind] for x in xs)
        d.update(opens_per_life=mean(x['opens'] for x in period)/32,alive=sum(x['alive'] for x in period),
                 mean_solo=mean(x['solo'] for x in period),mean_pool=mean(x['net'] for x in period))
        summaries.append(d)
        print(a,z,*[round(x,4) for x in list(d.values())[2:]])
    save(ROOT/'zonal_summary.csv',summaries)
    transfers=[]
    for (a,z),xs in group(transit).items():
        for cut in [0,.4]:
            q=[x for x in xs if x['target_recall']>=cut]
            d=dict(arm=a,destination=z,cut=cut,n=len(q))
            for key in ('nonpositive','price_flip','crowd_flip','won','pair_won'):
                d[key]=sum(x[key] for x in q)
            transfers.append(d)
            print(*d.values())
    save(ROOT/'transfer_summary.csv',transfers)

if __name__=='__main__':main()
