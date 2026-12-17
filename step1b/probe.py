"""Step 1B-0. Causal acoustic trajectory cache and vectorized, feedback-free policies."""
import os
import sys
from pathlib import Path
from dataclasses import dataclass
import math

HERE = Path(__file__).resolve().parent
TSL = HERE.parents[1] / 'TSL'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE.parent / 'step1a'), str(TSL / 'experiments/hearing_benchmark_v1')]
from benchmark_core import FrozenModels, torch, np
from unseen_splits import DATA_ROOT
import world as w

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ROUNDS, SIZE, GENERATIONS = 100, 8, 24
CAL, TRAIN, DIAG, SWAP, MUT, TEST = range(610101,610107)
A_MIN = math.log(.005/.995)
LEN = w.FRAMES * ROUNDS
WIDTH = (209,602)


def frozen():
    bank=FrozenModels(DATA_ROOT, TSL/'checkpoints', DEVICE)
    base=bank.load6('A',20042,'M2')
    return base,bank.stage6_path/'A'


@dataclass
class Stream:
    latent: torch.Tensor
    outcome: np.ndarray
    release: np.ndarray


@torch.inference_mode()
def encode(base,raw):
    obs=torch.as_tensor(base.normalizer.transform(np.asarray(raw)),device=base.device,dtype=torch.float32)
    return base.encode(obs)[...,34:-1].contiguous()


def stream(base,seed,first,count):
    if seed not in (CAL,TRAIN,DIAG,TEST):
        raise ValueError('Probe stream not allowed')
    waves,labels,events=[],[],[]
    for life in range(first,first+count):
        gain,hist=w.calibration(seed,life)
        x=[]
        for j in range(ROUNDS):
            s=w.scene(seed,life,j)
            audio=w.render(s,s.identities[0])
            x.append(w.hear(audio,gain,hist))
            hist=audio[-2*w.HOP:]
            labels.append(s.outcome)
            events.append(s.release or -1)
        waves.append(np.concatenate(x))
    hidden=encode(base,waves)
    return Stream(hidden,np.reshape(labels,(count,ROUNDS)),np.reshape(events,(count,ROUNDS)))


def matched(base):
    gain,history=w.calibration(SWAP,0)
    segments,at=[],[]
    for i in range(1000):
        s=w.scene(SWAP,0,i)
        if s.release is None:
            segments.extend(w.alternatives(s,gain,history)[:2])
            at.append([s.onset+j-1 for j in (6,40,90)])
        if len(at)==32:
            break
    return encode(base,segments),np.array(at)


def leak(values,alpha):
    """Inclusive one-pole filter via lower triangular blocks. One fresh state per life."""
    n,l,t,d=values.shape
    block=128
    pad=(-t)%block
    blocks=(t+pad)//block
    if pad:
        values=torch.nn.functional.pad(values,(0,0,0,pad))
    a=alpha.view(n,1,1)
    decay=1-a
    k=torch.arange(block,device=values.device)
    offset=k[:,None]-k[None,:]
    local=(a*decay.pow(offset.clamp_min(0))).masked_fill(offset<0,0.)
    y=values.reshape(n,l*blocks,block,d)
    within=(local[:,None]@y).reshape(n,l,blocks,block,d)
    ends=within[:,:,:,-1,:]
    j=torch.arange(blocks,device=values.device)
    previous=j[:,None]-j[None,:]-1
    carry=decay.pow(previous.clamp_min(0)*block).masked_fill(previous<0,0.)
    init=carry[:,None]@ends
    scale=decay.pow(k+1).view(n,1,1,block,1)
    return (within+init.unsqueeze(-2)*scale).reshape(n,l,-1,d)[:,:,:t]


def tensor(a):
    return torch.as_tensor(a,dtype=torch.float32,device=DEVICE)


@torch.inference_mode()
def forward(genes,h):
    p=tensor(genes)
    n,l,t=len(p),h.size(0),h.size(1)
    x=h.reshape(1,l*t,24).expand(n,-1,-1)
    if p.size(1)==602:
        signals=torch.tanh(x@p[:,209:401].reshape(n,8,24).transpose(1,2)+p[:,None,401:409])
        memory=leak(signals.reshape(n,l,t,8),p[:,601].sigmoid())
        x=x+memory.reshape(n,l*t,8)@p[:,409:601].reshape(n,24,8).transpose(1,2)
    elif p.size(1)!=209:
        raise ValueError('Unknown genotype')
    layer=torch.tanh(x@p[:,:192].reshape(n,8,24).transpose(1,2)+p[:,None,192:200])
    score=(layer*p[:,None,200:208]).sum(-1)+p[:,208,None]
    return score.reshape(n,l,t),x.reshape(n,l,t,24)


def initial(cal):
    rng=np.random.default_rng([MUT,0])
    g=np.zeros((SIZE,602),np.float32)
    for start,end,dim in ((0,200,24),(200,208,8),(209,409,24)):
        g[:,start:end]=rng.uniform(-dim**-.5,dim**-.5,(SIZE,end-start))
    a=np.exp(rng.uniform(np.log(.005),np.log(.5),SIZE))
    g[:,601]=np.log(a/(1-a))
    result=[]
    for width in WIDTH:
        z=g[:,:width].copy()
        scores=forward(z,cal)[0].cpu().numpy()
        z[:,208]=-np.quantile(scores,.995,axis=(1,2))
        if np.max(abs(z[:,208]))>5:
            raise ValueError('Calibration exceeds bounds')
        result.append(z)
    np.testing.assert_array_equal(result[0],result[1][:,:209])
    return result


def perturb(parents,gen):
    rng=np.random.default_rng([MUT,gen])
    scale=np.full(602,.012)
    scale[208]=.004
    scale[409:601]=.04
    scale[601]=.25
    delta=rng.standard_normal((SIZE,2,602))*scale[None,None,:]*np.array([.25,1])[None,:,None]
    delta=delta[:,:,:parents.shape[1]].astype('float32')
    delta=np.stack([delta,-delta],axis=2).reshape(SIZE*4,-1)
    kids=np.repeat(parents,4,axis=0)+delta
    np.clip(kids[:,:601],-5,5,out=kids[:,:601])
    if kids.shape[1]==602:
        np.clip(kids[:,601],A_MIN,0.,out=kids[:,601])
    return np.vstack([parents,kids])


def state_probe(g,background):
    h,at=background
    score,x=forward(g,h)
    ix=torch.arange(h.size(0),device=h.device)[:,None]
    when=torch.as_tensor(at.repeat(2,axis=0),device=h.device)
    z=x[:,ix,when]
    r=score[:,ix,when]
    dz=(z[:,::2]-z[:,1::2]).norm(dim=-1).cpu().numpy()
    ds=(r[:,::2]-r[:,1::2]).abs().cpu().numpy()
    return np.median(dz,axis=1),np.median(ds,axis=1)


class IssuedSurprise:
    """1B-1 interface test fixture only. Never used in the 24-D probe."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.queue=[]

    def step(self,observed,fit_and_predict):
        error=0.
        if len(self.queue)==5:
            error=float(np.mean((self.queue.pop(0)-observed[:32])**2))
        # The callback may update weights only after the prior prediction has matured.
        issued=fit_and_predict(observed)
        self.queue.append(np.asarray(issued).copy())
        return error
