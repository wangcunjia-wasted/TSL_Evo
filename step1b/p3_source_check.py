"""Post-hoc audit only: replay the complete preceding R0 slate on each R1 intake."""
import json
from concurrent.futures import ThreadPoolExecutor
from pilot3 import (load, pool_for, atomic_text, tag, HERE, np, seed, TRAIN,
                    ZONES, submit, listen, frozen, evaluate, fingerprint)


def inspect(path):
    cfg=json.loads((path/'config.json').read_text())
    rep=cfg['rep']
    base,_=frozen()
    assert cfg['fork']==32 and not cfg['smoke'] and fingerprint(base)==cfg['frozen_sha256']
    records=[]
    with ThreadPoolExecutor(4) as pool:
        for gen in range(4,33,4):
            b=ZONES[1]
            jobs=submit(pool,seed(rep,TRAIN,1,gen),4,b)
            previous,_=load(path,gen-2)
            winners,log=load(path,gen-1)
            intake=load(path,gen,True)
            sound=listen(base,jobs,b)
            for arm in range(3):
                src,dst=tag(arm,0,'on'),tag(arm,1,'on')
                g,_,_=pool_for(rep,0,gen-1,'on',previous[src],None)
                order=log['records'][src]['top']
                np.testing.assert_array_equal(g[order],winners[src].genes)
                with np.load(path/f'g{gen-1:02d}.npz',allow_pickle=False) as f:
                    original=f['counts_'+src]
                with np.load(path/f'g{gen:02d}.npz',allow_pickle=False) as f:
                    slots=intake['records'][dst]['immigrant_slots']
                    sent=f['counts_'+dst][slots[::2]]
                target=evaluate(g,sound)
                np.testing.assert_array_equal(target[order[:2]],sent)
                for slot,(o,r) in enumerate(zip(original,target)):
                    group='elite' if slot in order[:2] else 'other_parent' if slot in order else 'discarded'
                    records.append(dict(gen=gen,arm=arm,slot=slot,group=group,
                                        source_net=o[:,0].mean()/1e6,source_opens=o[:,3].mean(),
                                        net=r[:,0].mean()/1e6,opens=r[:,3].mean(),
                                        survival=int((r[:,1]<0).sum())))
    summary={}
    for group in ('elite','other_parent','discarded'):
        rows=[x for x in records if x['group']==group]
        summary[group]=dict(n=len(rows),active=int(sum(x['opens']>0 for x in rows)),
                            above_silence=sum(bool(x['net']>-1) for x in rows),
                            profitable=sum(bool(x['net']>0) for x in rows),
                            live=sum(x['survival'] for x in rows),max_net=max(x['net'] for x in rows))
    print(summary)
    atomic_text(path/'source_check.json',dict(summary=summary,records=records,
                                            frames=len(records)*64000,branch_frames=len(records)*64000*2//3))


if __name__=='__main__':
    inspect(HERE/'runs'/'pilot3_r0')

