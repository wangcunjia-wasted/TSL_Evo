"""Step A. All intervals in samples, all money in 1/840 points."""
import numpy as np
from numba import njit
from typing import NamedTuple

UNIT=840
COSTS=(2.,1.10,.55)
ARMS=('M0','M0_half','M1a','M1b','M1c','M2')
SCALES=np.repeat(np.array([.3,1,2.5],np.float32),32)


def proposals(rep):
    rng=np.random.default_rng(310000000+rep)
    std=np.full(1089,.035,np.float32)
    std[208]=.04
    std[209:273]=.08
    x=rng.standard_normal((8,48,1089)).astype('float32')*std
    return np.stack((x,-x),axis=2).reshape(8,96,1089)*SCALES[None,:,None]


def mutants(genes,delta,arm,seat,j):
    d=delta[seat,j].copy()
    if arm=='M0_half':
        d*=.5
    elif arm=='M1a':
        d[:,:273]=0
        d[:,849:1041]=0
        d[:,1065:]=0
    elif arm=='M1b':
        d[:,:849]=0
        d[:,1041:1065]=0
    elif arm=='M1c':
        d[:,273:]=0
    elif arm not in ('M0','M2'):
        raise ValueError(arm)
    return np.clip(genes[seat]+d,-5,5)


def merge(a,b):
    return a+np.float32(.5)*(b-a)


class Trace(NamedTuple):
    fired: np.ndarray
    hit: np.ndarray
    pre: np.ndarray
    post: np.ndarray

    def take(self,idx):
        return Trace(*(x[idx] for x in self))


@njit
def _events(requests,release,lo,hi):
    n,l,t=requests.shape
    r=release.shape[1]
    assert t==160*r and l==len(release)
    fired=np.zeros_like(requests)
    hits=np.zeros((n,l,r),np.int8)
    pre=np.zeros_like(hits)
    post=np.zeros_like(hits)
    for i in range(n):
        for h in range(l):
            last=-9600
            for j in range(r):
                rel=release[h,j]
                start=j*160
                for k in range(160):
                    if not requests[i,h,start+k]:
                        continue
                    u=(k+1)*640
                    now=start*640+u
                    if now-last<9600:
                        continue
                    last=now
                    fired[i,h,start+k]=True
                    if u<rel:
                        pre[i,h,j]+=1
                        hits[i,h,j]=int(lo<=rel-u<=hi)
                    else:
                        post[i,h,j]+=1
    return fired,hits,pre,post


def trace(req,s,b):
    # The earliest release in these bands is later than the maximum capture lag.
    assert np.all((s.releases<0)|(s.releases>b.end_ms*16))
    return Trace(*_events(req,s.releases,b.warm_ms*16,b.end_ms*16))


def rates(energy):
    return np.array([0]+[min(10*UNIT,energy*UNIT//k) for k in range(1,9)],dtype=np.int64)


def net(t,opponents,cost,energy=36):
    return (rates(energy)[opponents+t.hit]*t.hit-UNIT-
            round(cost*UNIT)*(t.pre.astype('int64')+t.post)).sum(2)


@njit
def _replay(hit,pre,post,worlds,prices,rate):
    # Worlds reference rows in one table. Each replacement has seven intact opponents.
    _,lives,rounds=hit.shape
    deaths=np.full((len(prices),len(worlds),8,lives),-1,np.int16)
    for q,price in enumerate(prices):
        for a in range(len(worlds)):
            for life in range(lives):
                money=np.full(8,20*840,np.int64)
                for j in range(rounds):
                    k=0
                    for i in range(8):
                        if money[i]<=0:
                            continue
                        ix=worlds[a,i]
                        money[i]-=840+price*pre[ix,life,j]
                        if money[i]<=0:
                            deaths[q,a,i,life]=j+1
                        else:
                            k+=hit[ix,life,j]
                    for i in range(8):
                        if money[i]<=0:
                            continue
                        ix=worlds[a,i]
                        money[i]+=rate[k]*hit[ix,life,j]-price*post[ix,life,j]
                        if money[i]<=0:
                            deaths[q,a,i,life]=j+1
    return deaths


def replay(parents,prices,energy=36,child=None,seats=None):
    if len(parents.hit)!=8: raise ValueError('expected eight parents')
    table=parents[1:]
    worlds=np.arange(8,dtype=np.int64)[None,:]
    if child is not None:
        assert len(child.hit)==len(seats) and np.all((0<=seats)&(seats<8))
        table=tuple(np.concatenate([a,b]) for a,b in zip(table,child[1:]))
        worlds=np.repeat(worlds,len(seats),axis=0)
        worlds[np.arange(len(seats)),seats]=8+np.arange(len(seats))
    p=np.rint(np.array(prices)*UNIT).astype('int64')
    assert np.allclose(p/UNIT,prices)
    return _replay(*table,worlds,p,rates(energy))


def features(x,y):
    return dict(early=(x.hit*(y==0)).sum(2),late=(x.hit*(y==1)).sum(2),
                opens=(x.pre+x.post).sum(2),false_rounds=(((x.pre+x.post)>0)&(y==2)).sum(2))


def screen(dl,do):
    return (dl>=5)&(do<=100)


def confirmed(initial_delta,new_delta,added,normal_hits,swap_hits,late_total):
    return (initial_delta>0)&(new_delta>0)&(added>0)&((normal_hits-swap_hits)*10>=late_total)

