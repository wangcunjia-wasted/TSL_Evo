"""Shared resource settlement, independent of neural architecture. Units are 1/840."""
from dataclasses import dataclass
import numpy as np

UNIT=840
N=8
CAP=10*UNIT
PRICE=2*UNIT
BUDGET=36
ARMS=('C0','C1','C2')


@dataclass
class Plays:
    hit: np.ndarray
    before: np.ndarray
    after: np.ndarray

    def take(self,idx):
        return Plays(self.hit[idx],self.before[idx],self.after[idx])

    @property
    def fees(self):
        return UNIT+PRICE*(self.before.astype(np.int64)+self.after)


def actions(fires,release):
    """Cache accepted openings and rewards before sharing. Last opening crosses rounds."""
    n,l,t=fires.shape
    nr=release.shape[1]
    if t!=nr*160 or release.shape[0]!=l:
        raise ValueError('shape')
    hit=np.zeros((n,l,nr),np.int8)
    before,after=np.zeros_like(hit),np.zeros_like(hit)
    for i in range(n):
        for j in range(l):
            last=-9600
            for step in np.flatnonzero(fires[i,j]):
                time=(int(step)+1)*640
                if time-last<9600:
                    continue
                last=time
                r=int(step)//160
                rel=int(release[j,r])
                lag=rel-(time-r*160*640)
                if lag>0:
                    before[i,j,r]+=1
                    # Latest accepted opening strictly before release determines validity.
                    hit[i,j,r]=3840<=lag<=8640
                else:
                    after[i,j,r]+=1
    return Plays(hit,before,after)


def shares(energy=BUDGET):
    if not isinstance(energy,int) or energy<=0:
        raise ValueError('positive integer food budget')
    return np.array([0]+[min(CAP,energy*UNIT//i) for i in range(1,N+1)],np.int64)


def payoff(a,opponents,energy=BUDGET):
    """Per candidate and per life. opponents counts only the other seven seats."""
    if np.any(opponents<0) or np.any(opponents>=N):
        raise ValueError('seat count')
    return (a.hit*shares(energy)[opponents+1]-a.fees).sum(2)


def potential(pond,energy=BUDGET):
    return int(shares(energy).cumsum()[pond.hit.sum(0)].sum()-pond.fees.sum())


def partition(plays,idx,energy=BUDGET):
    x=plays.take(idx)
    k=x.hit.sum(0)
    return (x.hit*shares(energy)[k]-x.fees).sum(2)


def select(arm,a,order,keys,rivals=None):
    """Gauss-Seidel order: a later seat sees prior accepted replacements."""
    if arm not in ARMS or len(a.hit)!=56 or sorted(order)!=list(range(N)):
        raise ValueError('arm, candidate count or update order')
    if arm=='C1' and (rivals is None or len(rivals.hit)!=7):
        raise ValueError('C1 needs seven frozen opponents')
    curr=np.arange(N)
    joint=a.hit[:N].sum(0)
    fixed=rivals.hit.sum(0) if arm=='C1' else np.zeros_like(joint)
    values=np.zeros((56,a.hit.shape[1]),np.int64)
    change=np.zeros(N,np.int64)
    for i in order:
        idx=np.r_[i,np.arange(8+6*i,14+6*i)]
        other=joint-a.hit[i] if arm=='C2' else fixed
        values[idx]=payoff(a.take(idx),other)
        sums=values[idx].sum(1)
        if sums.max()>sums[0]:
            tied=idx[sums==sums.max()]
            chosen=tied[np.argmin(keys[tied])]
            curr[i]=chosen
            change[i]=sums.max()-sums[0]
            joint+=a.hit[chosen]-a.hit[i]
    if arm=='C2':
        if potential(a.take(curr))-potential(a.take(np.arange(N)))!=change.sum():
            raise AssertionError('potential check failed')
        final=partition(a,curr)
    else:
        final=values[curr]
    return curr,values,final,change


def live(a,energy=BUDGET):
    """Living recipients share simultaneously. No feedback, so pre/post fees may be grouped."""
    n,l,r=a.hit.shape
    if n!=N: raise ValueError('exactly eight seats')
    cash=np.full((n,l),20*UNIT,dtype=np.int64)
    death=np.full((n,l),-1,np.int64)
    got=np.zeros_like(a.hit)
    receipts=np.zeros(a.hit.shape,np.int64)
    rate=shares(energy)
    for j in range(r):
        # Debit only until death. A payment that kills a seat cannot be recovered.
        for phase,opens in enumerate((a.before[:,:,j],a.after[:,:,j])):
            if not phase:
                cash-=UNIT*(cash>0)
            cash-=PRICE*np.minimum(opens,np.maximum(0,(cash+PRICE-1)//PRICE))
            death[(cash<=0)&(death<0)]=j+1
            if not phase:
                who=(cash>0)&(a.hit[:,:,j]>0)
                got[:,:,j]=who
                receipts[:,:,j]=who*rate[who.sum(0)]
                cash+=receipts[:,:,j]
    assert (receipts.sum(0)<=energy*UNIT).all()
    return death,cash,got,receipts


def summary(pond,labels,energy=BUDGET):
    death,cash,hits,gain=live(pond,energy)
    l,r=labels.shape
    scores=partition(pond,np.arange(N),energy)/(UNIT*r)
    result=dict(ghost_mean=float(scores.mean()),ghost_seats=scores.mean(1).tolist(),
                lives=l,live_seats=(death<0).sum(1).tolist(),
                alive_by_life=(death<0).sum(0).tolist(),alive=int((death<0).sum()),
                any_alive=int((death<0).any(0).sum()),profitable=int((cash>20*UNIT).sum()),
                death_round=death.tolist())
    for i,k in enumerate(('early','late')):
        count=hits.sum(0)[labels==i]
        paid=gain.sum(0)[labels==i]
        result[k]=dict(events=len(count),unclaimed=int((count==0).sum()),
                       recipients_hist=np.bincount(count,minlength=N+1).tolist(),
                       energy=float(paid.sum()/UNIT),unused=float(len(count)*energy-paid.sum()/UNIT))
    return result

