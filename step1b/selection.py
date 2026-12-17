"""Replay only non-idle events with Step 1A's unchanged Collector."""
import hashlib
from probe import np, w, ROUNDS, SIZE, LEN, forward


def replay(fires,truth,release):
    fixed=w.Collector(counterfactual=True)
    live=w.Collector()
    good=np.zeros(3,dtype=int)
    late_inside=late_commands=0
    frame_offset=0
    ids=np.flatnonzero(fires)+1
    ends=np.searchsorted(ids,np.arange(1,ROUNDS+1)*w.FRAMES,side='right')
    start=0
    for i,stop in enumerate(ends):
        fixed.metabolism(frame_offset)
        if live.alive:
            live.metabolism(frame_offset)
        available=int(release[i])
        arriving=frame_offset+available if available>0 else None
        kind=truth[i]
        count=fixed.opens
        for idx in ids[start:stop]:
            t=int(idx)*w.HOP
            if kind==1:
                late_commands+=1
                late_inside+=int(w.WARM<=frame_offset+available-t<=w.END)
            if arriving is not None and arriving<=t:
                good[kind]+=fixed.release(arriving)
                if live.alive:
                    live.release(arriving)
                arriving=None
            fixed.trigger(t)
            if live.alive:
                live.trigger(t)
        if arriving is not None:
            good[kind]+=fixed.release(arriving)
            if live.alive:
                live.release(arriving)
        if kind==2:
            good[2]+=int(fixed.opens>count)
        frame_offset+=w.FRAMES*w.HOP
        start=stop
    return dict(net=(fixed.energy-20)/ROUNDS,alive=int(live.alive),live_end=live.energy,death=live.death,
                requested=len(ids),opens=fixed.opens,rejected=fixed.blocked,early_hits=int(good[0]),
                late_hits=int(good[1]),empty_opens=int(good[2]),late_inside=late_inside,
                late_commands=late_commands)


def summarize(fires,stream):
    rows=[replay(x,y,t) for x,y,t in zip(fires,stream.outcome,stream.release)]
    total=lambda key:sum(row[key] for row in rows)
    n=len(rows)
    amounts=np.bincount(stream.outcome.ravel(),minlength=3)
    metrics=dict(net=total('net')/n,survival=total('alive'),positive=sum(r['net']>0 for r in rows),
                 viable=sum(r['alive'] and r['net']>0 for r in rows),requests=total('requested')/n,
                 opens=total('opens')/n,opens_per_trial=total('opens')/(n*ROUNDS),
                 rejected=total('rejected')/total('requested') if total('requested') else None,
                 early=total('early_hits')/int(amounts[0]),late=total('late_hits')/int(amounts[1]),
                 false_open=total('empty_opens')/int(amounts[2]),
                 late_focus=total('late_inside')/total('late_commands') if total('late_commands') else None,
                 trajectory=hashlib.sha256(np.packbits(fires).tobytes()).hexdigest(),lives=rows)
    return metrics


def evaluate(g,stream):
    results=[]
    for i in range(0,len(g),SIZE):
        scores=forward(g[i:i+SIZE],stream.latent)[0].cpu().numpy()
        if not np.isfinite(scores).all():
            raise ArithmeticError('Non-finite action score')
        for fire in scores>0:
            results.append(summarize(fire,stream))
    return results


def select(rows,reserve):
    order=sorted(range(len(rows)),key=lambda i:-rows[i]['net'])
    if not reserve:
        return order[:SIZE]
    chosen=order[:4]
    for low,high in ((0,10),(10,50),(50,150),(150,float('inf'))):
        free=[i for i in order if i not in chosen and low<rows[i]['requests']<=high]
        if free:
            chosen.append(free[0])
    for active in (True,False):
        for i in order:
            if len(chosen)==SIZE:
                break
            if i not in chosen and (not active or rows[i]['requests']>0):
                chosen.append(i)
    return chosen


def progress(rows):
    fit=np.array([r['net'] for r in rows])
    diffs=fit[SIZE:]-np.repeat(fit[:SIZE],4) if len(rows)>SIZE else np.array([])
    return dict(unique=len({r['trajectory'] for r in rows}),
                nonzero=int(np.count_nonzero(diffs)),improving=int((diffs>0).sum()),
                quantiles=np.quantile(diffs,[0,.25,.5,.75,1]).tolist() if len(diffs) else [],
                deltas=diffs.tolist())
