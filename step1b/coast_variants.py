"""Post hoc analysis of pre-selection mutations, without re-running or editing evolution."""
from coast_summary import RUN, ARMS, np, json


def inspect_mutations(folder, end=240):
    entries={a:[] for a in ARMS}
    for g in range(1,end+1):
        with np.load(folder/f'g{g:02d}.npz',allow_pickle=False) as f:
            logs=json.loads(f['log'].item())['records']
            for a in ARMS:
                r=f['counts_'+a].sum(1)
                baseline=np.repeat(r[:8],6,axis=0)
                delta=r[8:]-baseline
                ids=np.arange(8,56)
                won=ids==np.repeat(logs[a]['selected'],6)
                assert np.all(delta[won,0]>0)
                solo_ceiling=840*(10*(r[8:,2]+r[8:,3])-2*r[8:,1]-400)
                entries[a].append(np.column_stack([delta,r[8:,3],won,ids,np.full(48,g),
                                                    solo_ceiling-baseline[:,0]]))
    results={}
    for a,items in entries.items():
        z=np.concatenate(items)
        def stats(mask):
            x=z[mask]
            if not len(x):
                return {'n':0,'wins':0,'kept':0,'fail_even_alone':0}
            return dict(n=len(x),wins=int((x[:,0]>0).sum()),kept=int(x[:,6].sum()),
                 fail_even_alone=int((x[:,9]<=0).sum()),
                 median_net_change=float(np.median(x[:,0])/(840*400)),
                 median_more_opens=float(np.median(x[:,1])),
                 median_more_early=float(np.median(x[:,2])),
                 median_more_late=float(np.median(x[:,3])),
                 median_more_false_rounds=float(np.median(x[:,4])))
        w=z[z[:,6]>0]
        results[a]=dict(trials=len(z),accepted=len(w),any_late=stats(z[:,5]>0),
            extra=stats(z[:,3]>0),extra_10=stats(z[:,3]>=10),
            extra_early=stats(z[:,2]>0),extra_early_10=stats(z[:,2]>=10),
            max_kept_extra_early=int(w[:,2].max()) if len(w) else None,
            max_extra=int(z[:,3].max()),max_kept_extra=int(w[:,3].max()) if len(w) else None,
            max_winning_extra=int(z[z[:,0]>0,3].max()) if np.any(z[:,0]>0) else None,
            max_kept_hits=int(w[:,5].max()) if len(w) else None)
    return results


if __name__=='__main__':
    out=[inspect_mutations(RUN/f'pilot5_r{rep}') for rep in range(3)]
    target=RUN/'pilot5_variants.json'
    target.write_text(json.dumps(out,allow_nan=False,indent=2),encoding='utf8')
