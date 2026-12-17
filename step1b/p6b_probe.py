"""Same-prefix cue transplants. No scores or state are returned to evolution."""
from dataclasses import dataclass
import numpy as np
from numba import njit
from pilot4 import torch, BANDS, Sound, w
from pilot2 import make_scene_biome
from p4_gru import forward
from p6_physics import trace

# Latest actionable time = 45*40 + 1840 + 25 - 240 ms < 86 frames.
WIDTH=88


def hearing(key,l,rounds):
    amp,hist=w.calibration(key,l)
    raw=[]; alternatives=[]; events=[]
    for j in range(rounds):
        s=make_scene_biome(key,l,j,BANDS[3])
        wave=w.render(s,s.outcome)
        f=w.hear(wave,amp,hist)
        raw.append(f)
        if s.outcome!=2:
            # A clued copy verifies that replay from the saved prefix is exact.
            alternatives.append(np.stack([f[:WIDTH],
                w.hear(w.render(s,2),amp,hist)[:WIDTH],w.hear(s.noise,amp,hist)[:WIDTH]]))
        hist=wave[-2*w.HOP:]
        events.append((s.outcome,s.release or -1,s.onset))
    return np.concatenate(raw),alternatives,np.asarray(events)


@dataclass
class Panel:
    sound: Sound
    twins: torch.Tensor
    life: np.ndarray
    trial: np.ndarray
    mask: np.ndarray


@torch.inference_mode()
def panel(base,pool,key,lives=8,rounds=100):
    assert key>=420000000
    jobs=[pool.submit(hearing,key,i,rounds) for i in range(lives)]
    raw,alt,events=zip(*(j.result() for j in jobs))
    y,rel,on=np.asarray(events).transpose(2,0,1)
    life,trial=np.nonzero(y<2)
    def obs(x):
        return torch.as_tensor(base.normalizer.transform(x),device=base.device,dtype=torch.float32)
    xl=base.model.input_proj(obs(np.stack(raw)))
    full=[]; before=[]; state=None
    for j in range(rounds):
        z,state=base.model.recurrent(xl[:,j*160:(j+1)*160],state)
        before.append(state)
        full.append(z)
    pre=torch.stack([torch.zeros_like(state)]+before[:-1],dim=2)
    start=pre[:,life,trial].repeat_interleave(3,dim=1).contiguous()
    orig=base.model.latent(torch.cat(full,dim=1)).contiguous()
    twins=obs(np.concatenate([np.stack(a) for a in alt if len(a)]).reshape(3*len(life),WIDTH,-1))
    alt_state,_=base.model.recurrent(base.model.input_proj(twins),start)
    twin_latent=base.model.latent(alt_state).contiguous()
    ref=orig.reshape(lives,rounds,160,24)[life,trial,:WIDTH]
    torch.testing.assert_close(twin_latent[::3],ref,rtol=2e-5,atol=1e-5)
    lag=rel[life,trial,None]-640*(1+np.arange(WIDTH))
    mask=(lag>=240*16)&(lag<=540*16)
    assert np.all(mask.sum(1)>=7) and not mask[:,-1].any()
    return Panel(Sound(orig,y.copy(),rel.copy(),on.copy(),BANDS[3]),twin_latent,life,trial,mask)


def from_prefix(g,x,initial):
    # Native GRU reference with a distinct recurrent state for each branched trial.
    vals=[]
    for i,p in enumerate(g):
        h,_=torch._VF.gru(x,initial[i:i+1].contiguous(),
           [p[273:849].view(24,24),p[849:1041].view(24,8),p[1041:1065],p[1065:]],
           True,1,0.,False,False,True)
        y=x@p[:192].view(8,24).T+p[192:200]+h@p[209:273].view(8,8).T
        vals.append((y.tanh()*p[200:208]).sum(-1)+p[208])
    return torch.stack(vals)


@njit
def accepted(requested,prior,mask):
    # prior encodes frames since the last pre-round opening at t=0 (cap 15).
    n,m,k,width=requested.shape
    used=np.zeros((n,m,k),np.bool_)
    for i in range(n):
        for j in range(m):
            for c in range(k):
                last=-prior[i,j]
                for f in range(width):
                    if requested[i,j,c,f] and f+1-last>=15:
                        last=f+1
                        if mask[j,f]:
                            used[i,j,c]=True
    return used


def gate_medians(p,h,mem):
    med=[]
    for i,one in enumerate(p):
        prior=torch.cat((torch.zeros_like(mem[i,:,:1]),mem[i,:,:-1]),dim=1)
        z=(h@one[273:849].view(24,24)[8:16].T+one[1049:1057]+
           prior@one[849:1041].view(24,8)[8:16].T+one[1073:1081]).sigmoid()
        med.append(np.median(z.cpu().numpy(),axis=(0,1)).tolist())
    return med


@torch.inference_mode()
def diagnose(genes,panel):
    s=panel.sound
    l,j=panel.life,panel.trial
    p=torch.as_tensor(genes,device=s.latent.device)
    score,m=forward(genes,s.latent)
    assert torch.isfinite(score).all()
    z=gate_medians(p,s.latent,m)
    ref=score.cpu().numpy()
    actual=trace(ref>0,s,BANDS[3])
    prefix=m[:,l,np.maximum(0,j*160-1)].clone()
    prefix[:,j==0]=0
    alt=from_prefix(p,panel.twins,prefix.repeat_interleave(3,dim=1))
    v=alt.cpu().numpy().reshape(len(p),len(l),3,WIDTH)
    target=ref.reshape(len(p),len(s.outcomes),-1,160)[:,l,j,:WIDTH]
    err=float(np.max(np.abs(v[:,:,0]-target)))
    if err>2e-4:
        raise ValueError(('branched score does not reproduce actual score',err))
    v[:,:,0]=target
    prev=np.pad(actual.fired,((0,0),(0,0),(15,0)))
    prior=np.full((len(p),len(j)),15,np.int32)
    for back in range(14,-1,-1):
        prior[prev[:,l,15+160*j-back-1]]=back
    mask=panel.mask
    fired=accepted(v>0,prior,mask)
    np.testing.assert_array_equal(fired[:,:,0],actual.hit[:,l,j])
    asked=((v>0)&mask[None,:,None,:]).any(3)
    assert not (fired&~asked).any()
    means=(v*mask[None,:,None,:]).sum(3)/mask.sum(1)[None,:,None]
    out=[]
    for i in range(len(p)):
        entry=dict(z=z[i],max_error=err)
        for kind,lab in enumerate(('early','late')):
            idx=s.outcomes[l,j]==kind
            count=int(idx.sum())
            assert count
            a=means[i,idx]
            request=asked[i,idx]
            ok=fired[i,idx]
            diff=a[:,0:1]-a[:,1:]
            entry[lab]=dict(events=count,mean=a.mean(0).tolist(),above= (diff>0).sum(0).tolist(),
                     below=(diff<0).sum(0).tolist(),diff=diff.mean(0).tolist(),
                     requests=request.sum(0).tolist(),hits=ok.sum(0).tolist(),
                     cooldown=(request&~ok).sum(0).tolist())
        out.append(entry)
    return out,ref>0,actual
