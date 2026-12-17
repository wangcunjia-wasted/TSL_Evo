"""Conditional tests for a surviving B3 descendant. Kept outside evolution."""
from concurrent.futures import ThreadPoolExecutor
import json
from pilot4 import (key, HERE, load, BANDS, np, torch, w, frozen, fingerprint,
                    atomic_text, metrics, forward, encode)
from p3_core import make_scene_biome


def gap_life(seed,life,jitter,exam=0,rounds=100):
    """Change only the background after each opportunity. Constant total duration."""
    amp,hist=w.calibration(seed,life)
    lens=np.full(rounds,160)
    if jitter:
        lens+=w.rng(seed,life,77).permutation(np.array([-20,20]*(rounds//2)))
    features,events=[],[]
    for j,n in enumerate(lens):
        s=make_scene_biome(seed,life,j,BANDS[3])
        audio=w.render(s,s.identities[exam])
        if n>160:
            # Continue the original coloured background generator beyond the normal end.
            rnd=w.rng(seed,life,5,j)
            w.background(rnd,160*w.HOP)
            mult=rnd.uniform(.8,1.18)
            bg=w.background(w.rng(seed,life,5,j),n*w.HOP)
            audio=np.concatenate((audio,mult*bg[160*w.HOP:]))
        else:
            audio=audio[:n*w.HOP]
        features.append(w.hear(audio,amp,hist))
        hist=audio[-2*w.HOP:]
        events.append((n,s.outcome,s.release or -1,s.onset+9))
    return np.concatenate(features),np.asarray(events)


def replay(fire,events):
    """Event-level chronological check. One energy unit per 6.4 seconds on average."""
    row=np.zeros(9,np.int64)
    row[1]=-1
    total,offset,last=200000,0,-w.READY
    for n,y,r,_ in events:
        total-=10000
        if total<=0 and row[1]<0:
            row[1]=offset*w.HOP
        before=row[3]
        calls=np.flatnonzero(fire[offset:offset+n])+1
        for i in np.append(calls,n+1):
            t=(offset+i)*w.HOP
            if 0<r<=i*w.HOP:
                if 240*w.MS<=offset*w.HOP+r-last<=540*w.MS:
                    total+=100000
                    row[4+y]+=1
                    row[8]+=row[1]<0
                r=-1
            if i>n:
                continue
            row[2]+=1
            if t-last>=w.READY:
                last=t
                row[3]+=1
                total-=20000
                if row[1]<0:
                    row[7]+=1
                    if total<=0:
                        row[1]=t
        row[6]+=y==2 and row[3]>before
        offset+=n
    row[0]=total-200000
    return row


def segments(x,events):
    starts=np.cumsum(events[:,:,0],1)-events[:,:,0]
    cuts=starts+events[:,:,3]
    edges=np.pad(cuts,((0,0),(1,1)))
    edges[:,-1]=x.size(1)
    slices=[(l,i,j) for l,c in enumerate(edges) for i,j in zip(c,c[1:])]
    size=max(j-i for _,i,j in slices)
    packed=x.new_zeros(len(slices),size,x.size(2))
    for k,(l,i,j) in enumerate(slices):
        packed[k,:j-i]=x[l,i:j]
    return packed,slices


@torch.inference_mode()
def predict(base,g,waves,events,mode):
    if mode not in ('normal','sham','gated','all'):
        raise ValueError(mode)
    if mode=='all':
        raw=torch.as_tensor(waves,device=base.device)
        packed,slices=segments(raw,events)
        h=encode(base,packed.cpu().numpy())
    else:
        h=encode(base,waves)
        if mode=='sham':
            copied,slices=segments(h,events)
            h=h.clone()
            for k,(l,i,j) in enumerate(slices):
                h[l,i:j]=copied[k,:j-i]
        if mode=='gated':
            h,slices=segments(h,events)
    scores=forward(g,h)[0][0].cpu().numpy()
    if mode in ('normal','sham'):
        return scores
    out=np.empty(waves.shape[:2],np.float32)
    for k,(l,i,j) in enumerate(slices):
        out[l,i:j]=scores[k,:j-i]
    return out


def battery(base,g,seed,count=8,rounds=100):
    out={}
    for jitter in (False,True):
        with ThreadPoolExecutor(4) as pool:
            waves,events=map(np.stack,zip(*pool.map(
                lambda l:gap_life(seed,l,jitter,rounds=rounds),range(count))))
        for mode in (('normal',) if jitter else ('normal','sham','gated','all')):
            score=predict(base,g,waves,events,mode)
            if mode=='normal':
                reference=score
            if mode=='sham':
                np.testing.assert_array_equal(reference,score)
            rows=np.stack([replay(v>0,e) for v,e in zip(score,events)])
            m=metrics(rows,events[:,:,1])
            m['net_per_second']=m['net']/6.4
            if not jitter:
                m['changed_actions']=int(np.count_nonzero((reference>0)!=(score>0)))
            out['gap' if jitter else mode]=m
    return out


@torch.inference_mode()
def same_background(base,g,seed):
    # One controlled cue per pair, exactly the same background and no release.
    # Align cuts to allow a real snapshot+copy of the two recurrent states.
    raw=[]
    for life in range(48):
        gain,hist=w.calibration(seed,life)
        j=0
        while True:
            scene=make_scene_biome(seed,life,j,BANDS[3])
            if scene.release is None:
                break
            j+=1
        for cue in (0,1,None):
            v=w.hear(scene.noise if cue is None else w.render(scene,cue),gain,hist)
            raw.append(v[scene.onset-24:scene.onset+90])
    obs=torch.as_tensor(base.normalizer.transform(np.stack(raw)),device=base.device)
    model=base.model
    cell=torch.nn.GRU(24,8,batch_first=True,device=base.device).eval()
    p=torch.as_tensor(g[0],device=base.device)
    for a,b in zip(cell.parameters(),(p[273:849],p[849:1041],p[1041:1065],p[1065:])):
        a.copy_(b.view_as(a))
    hidden,ear=model.recurrent(model.input_proj(obs[:,:33]))
    _,gate=cell(model.latent(hidden))
    result={}
    for mode in ('normal','sham','gated','all'):
        e=ear if mode=='normal' else ear.clone()
        h=gate if mode=='normal' else gate.clone()
        if mode in ('gated','all'):
            h.zero_()
        if mode=='all':
            e.zero_()
        z,_=model.recurrent(model.input_proj(obs[:,33:]),e)
        x=model.latent(z)
        m,_=cell(x,h)
        y=x@p[:192].view(8,24).T+p[192:200]+m@p[209:273].view(8,8).T
        v=(y.tanh()*p[200:208]).sum(-1)+p[208]
        if mode=='normal':
            ref=v
        if mode=='sham':
            assert torch.equal(ref,v)
        dif=(v[::3]-v[1::3]).abs()
        if mode=='all':
            assert dif.max().item()<1e-5
        result[mode]=dict(no_cue_any_request=int((v[2::3]>0).any(1).sum().item()),
                          no_cue_frames=int((v[2::3]>0).sum().item()),
                          max_score_gap=dif.max().item(),mean_score_gap=dif.mean().item(),
                          action_disagreements=int(((v[::3]>0)!=(v[1::3]>0)).sum().item()))
    return result


def main(path):
    d=json.loads((path/'pilot4_results.json').read_text())
    cfg=json.loads((path/'config.json').read_text())
    base,_=frozen()
    assert cfg['frozen']==fingerprint(base)
    finish=cfg['finish']
    state,_=load(path,finish)
    controls={}
    for k in d['pending_controls']:
        info=d['exams'][str(finish)]['results'][k]
        i=info['rank']-1
        g=state[k.removesuffix('_local')].genes[i:i+1]
        controls[k]=battery(base,g,key(cfg['rep'],7,3,finish))
        controls[k]['paired']=same_background(base,g,key(cfg['rep'],9,3,finish))
    atomic_text(path/'control_results.json',dict(eligible=list(controls),controls=controls))


if __name__=='__main__':
    main(HERE/'runs'/'pilot4_g240_r0')

