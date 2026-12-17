"""Pair end-of-run cue signs across two independent panels, without reselection."""
from p6b_tables import ARMS,ROOT,extract,match,sign,summarize,early
import csv

def category(x,y):
    a,b=sign(x),sign(y)
    return a if a==b else 'changed'

def main():
    data=extract()
    rows=[]
    for suffix in ('_stop',''):
        pairs=[p for a in ARMS for p in match(data[a+'3'+suffix,256],data[a+'3'+suffix,'confirm'])]
        for rep in [0,1,2,'all']:
            for code in ('+','-','?','changed','all','early_both'):
                xs=[y for x,y in pairs if (rep=='all' or y['rep']==rep) and
                    (code=='all' or category(x,y)==code or (code=='early_both' and early(x) and early(y)))]
                if not xs:continue
                z=summarize(xs)
                assert z['late_requests_target']==z['late_hits_target']+z['late_cooldown_target']
                rows.append(dict(branch='stop' if suffix else 'continue',rep=rep,sign=code,
                    negative_late_mean=sum(x['probe']['late']['mean'][0]<0 for x in xs),**z))
    with (ROOT/'direction.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for x in rows:
        if x['rep']=='all':print(*[x[k] for k in ('branch','sign','n','negative_late_mean','late_events',
                               'late_requests_target','late_cooldown_target','late_hits_target')])
if __name__=='__main__':
    main()
