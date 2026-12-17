"""Post-hoc inspection of fixed checkpoints. No optimization, no graduation exam."""
import json
import probe as p
from probe import np, w
from selection import evaluate
from analyze import read, sha

root=p.HERE/'runs/pilot1'


def saved(track,arm,g):
    name=f'P{arm}_{g:02d}'
    meta=read(root/track/(name+'.json'))
    return np.load(root/track/(name+'.npy'),allow_pickle=False)[meta['chosen']],meta['diagnostic']


def diagnostics():
    for path,h in read(root/'complete.json').items():
        if sha(root/path)!=h:
            raise ValueError(path)
    model,_=p.frozen()
    stream=p.stream(model,p.DIAG,0,4)
    pair=p.matched(model)
    onsets=np.asarray([[w.scene(p.DIAG,i,t).onset for t in range(100)] for i in range(4)])
    output={}
    for name,track,arm,g in (('initial','pure',1,0),('P0','pure',0,24),('P1','pure',1,24),
                              ('reserve_P0','reserve',0,24),('reserve_P1','reserve',1,24)):
        genes,records=saved(track,arm,g)
        repeat=evaluate(genes,stream)
        if [z['trajectory'] for z in repeat]!=[z['trajectory'] for z in records]:
            raise ValueError('Replay mismatch')
        scores=p.forward(genes,stream.latent)[0].cpu().numpy()
        z,s=p.state_probe(genes,pair)
        champion=genes[:1].copy()
        ablated=genes.copy()
        ablated[:,409:601]=0
        off_z,off_s=p.state_probe(ablated,pair)
        off_scores=p.forward(ablated,stream.latent)[0].cpu().numpy()
        # Clock and labels used below only after the policy has emitted all commands.
        counts=dict(total=0,cue_first_400ms=0,release_first_400ms=0,valid=0,other=0)
        for line in scores:
            for life in range(4):
                previous=-w.READY
                for tick in np.flatnonzero(line[life]>0):
                    now=(int(tick)+1)*w.HOP
                    if now-previous<w.READY:
                        continue
                    previous=now
                    trial=tick//w.FRAMES
                    time_in=(tick%w.FRAMES+1)*w.HOP
                    cue=onsets[life,trial]*w.HOP
                    release=stream.release[life,trial]
                    counts['total']+=1
                    if 0<=time_in-cue<=400*w.MS:
                        key='cue_first_400ms'
                    elif release>0 and 0<=time_in-release<=400*w.MS:
                        key='release_first_400ms'
                    elif w.WARM<=release-time_in<=w.END:
                        key='valid'
                    else:
                        key='other'
                    counts[key]+=1
        assert counts['total']==sum(r['opens'] for rec in records for r in rec['lives'])
        assert counts['valid']==sum(r['late_hits']+r['early_hits'] for rec in records for r in rec['lives'])
        output[name]=dict(opening_bins=counts,champion_score_max=float(scores[0].max()),
               score_max_off=float(off_scores[0].max()),action_flips=int(((scores[0]>0)!=(off_scores[0]>0)).sum()),
               champion_dist=z[0].tolist(),champion_off_dist=off_z[0].tolist(),
               champion_logit_gap=s[0].tolist(),champion_off_logit_gap=off_s[0].tolist(),
               median_elite_dist=np.median(z,axis=0).tolist(),
               median_elite_gap=np.median(s,axis=0).tolist())
        print(name,counts,'max',output[name]['champion_score_max'])
    return output


if __name__=='__main__':
    results=diagnostics()
    print(results['P1'])
    (p.HERE/'pilot1_diagnostic.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n',encoding='utf8')
