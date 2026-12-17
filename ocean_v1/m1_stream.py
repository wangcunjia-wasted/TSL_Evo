"""Incremental §102 rollout. One call per frame, no lookahead or pre-rendered world."""
from collections import deque
import numpy as np
from m1_probe import torch, HORIZON, FIRST_OUTPUT, WARMUP, sense
from s90_forgetting_core import (AnchoredForgettingRLSState, VersionedSlot, InstrumentedShadow,
    MIN_EVID, SCALE_WIN, SCALE_FLOOR, TARGET_CLIP, FIT_STAGES, build_rls_phi8, RLS_DIM)


class Ear:
    """All mutable state is local. Frozen chain is passed in, not pickled."""
    def __init__(self, mode):
        self.mode=mode
        self.t=-1
        self.hidden=self.last_spec=self.ema=None
        self.boot=[]
        self.slots=[]
        self.live=None
        self.n_saved=self.calls=0
        self.pending=deque()
        self.errors=deque(maxlen=SCALE_WIN)
        self.rls=AnchoredForgettingRLSState(np.zeros(RLS_DIM),gamma=.999)
        self.H=self.D=0.
        self.w=1.
        self.choice=None

    def settle(self,y):
        self.H*=.999
        self.D*=.999
        phis,labels=[],[]
        if self.pending and self.pending[0][0]==self.t-HORIZON:
            _,base,slots,items,scale,chosen=self.pending.popleft()
            eb=np.mean((base-y)**2)
            self.errors.append(eb)
            for slot,p in slots:
                slot.paired_errors.append((float(np.mean((p-y)**2)),float(eb)))
            for _,phi,p in items:
                phis.append(phi)
                labels.append(float(np.clip((eb-np.mean((p-y)**2))/scale,-TARGET_CLIP,TARGET_CLIP)))
            if chosen is not None:
                b=base.astype('f').astype(float)
                delta=chosen.astype('f').astype(float)-b
                self.H+=np.mean(delta*(y-b))
                self.D+=np.mean(delta**2)
        self.rls.step_frame(phis,labels)
        self.w=float(np.clip(self.H/self.D,0,1)) if self.D>0 else 1.

    def choose(self,key,y,rms):
        self.settle(y.astype(float))
        m=self.model
        n,writes=len(m.snapshots),len(m.writes)
        b=np.asarray(m.step(self.t,key,y,float(rms)),dtype=float)
        for i in range(n,len(m.snapshots)):
            self.slots.append(VersionedSlot(cid=f'snap:{i}',available_at=self.t,
                 delta=m.snapshots[i].delta.astype(float).copy(),is_live_saved=False))
        saved=m.saved is not None and m.saved.stats.count>0
        if len(m.writes)>writes:
            self.live=None
        if saved and self.live is None:
            self.n_saved+=1
            self.live=VersionedSlot(cid=f'saved:v{self.n_saved}',available_at=self.t,
                delta=m.saved.delta.astype(float).copy(),is_live_saved=True)
        mode=str(m.readout)
        slots=[]
        items=[]
        chosen=None
        best=0.
        self.choice=None
        scale=max(float(np.mean(self.errors)) if self.errors else SCALE_FLOOR,SCALE_FLOOR)
        for slot in self.slots+([self.live] if saved and self.live and mode!='saved' else []):
            if mode=='saved' and saved and np.max(abs(slot.delta-m.saved.delta))<=1e-12:
                continue
            if any(np.max(abs(slot.delta-s.delta))<=1e-12 for s,_ in slots):
                continue
            p=key.astype(float)@(self.prior+slot.delta)
            slots.append((slot,p))
            if len(slot.paired_errors)>=MIN_EVID:
                phi=build_rls_phi8(slot,p,b,mode,scale)
                items.append((slot.cid,phi,p))
                score=self.rls.score(phi)
                if score>best:
                    chosen,self.choice,best=p,slot.cid,score
        self.pending.append((self.t,b,slots,items,scale,chosen))
        self.calls+=int(chosen is not None)
        base=b.astype('f').astype(float)
        if chosen is None:
            return base
        return base+(self.w if self.mode=='online' else 1.)*(chosen.astype('f').astype(float)-base)

    @torch.inference_mode()
    def step(self,chain,power):
        self.t+=1
        obs,rms,self.last_spec=sense(power,self.last_spec,chain.adapter.normalizer)
        self.y=obs[:32].copy()
        self.ema=self.y.astype(float) if self.ema is None else .8*self.ema+.2*self.y.astype(float)
        if self.mode in ('passive','hold','ema'):
            return self.ema if self.mode=='ema' else self.y.astype(float)
        key,self.hidden=chain.adapter.model.encode(torch.from_numpy(obs)[None,None],self.hidden)
        key=key[0,0].numpy().copy()
        if self.t<=FIRST_OUTPUT:
            self.boot.append((key,self.y,rms))
            if self.t<FIRST_OUTPUT:
                return None
            keys,targets,levels=map(np.asarray,zip(*self.boot))
            assert len(keys)==WARMUP
            self.prior=chain.adapter.prior(torch.from_numpy(keys)[None])[0].numpy().astype(float)
            if self.mode!='frozen':
                self.model=InstrumentedShadow(self.prior,chain.base_penalty.copy(),HORIZON,chain.gate,
                    stages=FIT_STAGES,preview=chain.preview,trim=False,archive=True,block_write_idx=None)
                self.model.bootstrap(keys,targets,levels,FIRST_OUTPUT)
            self.boot.clear()
        if self.mode=='frozen':
            return key@self.prior
        return self.choose(key,self.y,rms)

