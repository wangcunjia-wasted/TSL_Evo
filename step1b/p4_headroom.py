"""Independent supervised feasibility test. No training state is exported to evolution."""
from concurrent.futures import ThreadPoolExecutor
import time
from probe import frozen, A_MIN
from p3_core import (torch, np, HERE, DEVICE, ZONES, w, multileak, accounts,
                     metrics, listen, submit)
from pilot3 import atomic_text, fingerprint

nn = torch.nn
TRAIN, CHECK = 18040001, 18040002


class Head(nn.Module):
    def __init__(self, gated):
        super().__init__()
        self.gated = gated
        if gated:
            self.branch = nn.GRU(24, 8, batch_first=True)
        else:
            self.branch = nn.Linear(24,8)
            self.readout = nn.Linear(8,24,bias=False)
            self.alpha = nn.Parameter(torch.logit(torch.exp(torch.linspace(np.log(.005),np.log(.5),8))))
        self.head = nn.Sequential(nn.Linear(32 if gated else 24,8),nn.Tanh(),nn.Linear(8,1))

    def forward(self,x):
        if self.gated:
            x = torch.cat((x,self.branch(x)[0]),-1)
        else:
            m = multileak(self.branch(x).tanh()[None],self.alpha.sigmoid()[None])
            x = x+self.readout(m[0])
        return self.head(x).squeeze(-1)


def ledger(scores, cut, s):
    b = s.biome
    r = accounts((scores>cut)[None],s.outcomes,s.releases,b.warm_ms*w.MS,b.end_ms*w.MS,
                 round(b.cost*10000),160,640,9600)[0]
    return metrics(r,s.outcomes)


def fit(s,gated,init=18401):
    torch.manual_seed(init)
    model = Head(gated).to(DEVICE)
    b = s.biome
    diff = s.releases[:,:,None] - np.arange(1,161)*w.HOP
    y = torch.tensor((diff>=b.warm_ms*16)&(diff<=b.end_ms*16),device=DEVICE).float().view(-1,320)
    x = s.latent.clone().view(-1,320,24)
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=(y.numel()-y.sum())/y.sum())
    opt=torch.optim.Adam(model.parameters(),lr=.01)
    gen=np.random.default_rng(18402)
    for k in range(800):
        index=gen.integers(len(x),size=32)
        loss=loss_fn(model(x[index]),y[index])
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p in model.parameters():
                if not gated and p is model.alpha:
                    p.clamp_(A_MIN,0.)
                else:
                    p.clamp_(-5.,5.)
    with torch.no_grad():
        scores=model.eval()(s.latent).cpu().numpy()
    cuts=np.unique(np.quantile(scores,np.r_[np.linspace(.92,1,161),.9999]))
    choices=[(ledger(scores,c,s)['net'],float(c)) for c in cuts]
    net,cut=max(choices)
    return model,dict(parameters=sum(p.numel() for p in model.parameters()),
                      last_batch_loss=loss.item(),train_net=net,cut=cut,
                      best_active_net=max(row[0] for row in choices if row[1]<scores.max()))


def main(repeats=False):
    start=time.perf_counter()
    base,_=frozen()
    path=HERE/'runs'/'p4_headroom'
    path.mkdir(exist_ok=True)
    report=dict(train=TRAIN,check=CHECK,frozen=fingerprint(base),results={})
    with ThreadPoolExecutor(4) as pool:
        for j in ((1,) if repeats else (1,3)):
            b=ZONES[j]
            train=listen(base,submit(pool,TRAIN+j*10,8,b),b)
            inits = (18403,18404,18405) if repeats else (18401,)
            models=[fit(train,flag,k) for k in inits for flag in (True,False)]
            for i,label in enumerate(w.EXAMS):
                s=listen(base,submit(pool,CHECK+j*10,8,b,i),b)
                with torch.inference_mode():
                    for model,obj in models:
                        obj[label]=ledger(model(s.latent).cpu().numpy(),obj['cut'],s)
            for idx,(model,obj) in enumerate(models):
                obj['init']=inits[idx//2]
                name=f'R{j}_'+('G1' if model.gated else 'P2')
                report['results'][name+('_'+str(obj['init']) if repeats else '')]=obj
                print(name,obj['train_net'],obj['clued'],flush=True)
            report['seconds']=time.perf_counter()-start
            atomic_text(path/('repeat.json' if repeats else 'audit.json'),report)

if __name__=='__main__':
    import sys
    main('--repeats' in sys.argv)
