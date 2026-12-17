"""Static islands. Common weather, separate populations. Training only sees normal cues."""
import numpy as np
from pilot4 import w,BANDS,Sound,encode
from pilot2 import make_scene_biome

ARMS=('West','East','Sym30')
PRIOR={'West':(.06,.24,.70),'East':(.24,.06,.70),'Sym30':(.15,.15,.70),'Coast':(.25,.25,.50)}
RES=(64,36,36,36)

def seed(rep,kind,z,g,a=0):
    if not (0<=rep<3 and 0<=kind<30 and 0<=z<4 and 0<=g<=256 and 0<=a<3):
        raise ValueError('out of development namespace')
    return 480000000+rep*1000000+kind*10000+z*1000+g*3+a

def labels(key,l,j,arm):
    e,late,_=PRIOR[arm]
    u=w.rng(key,l,1,j).random()
    y=0 if u<e else 1 if u<e+late else 2
    swap=2 if y==2 else int(w.rng(key,l,2,j).random()>=e/(e+late))
    v=w.rng(key,l,3,j).random()
    return (y,swap,0 if v<e else 1 if v<e+late else 2)

def weather(key,l,j):
    timing=w.rng(key,l,4,j)
    onset=int(timing.integers(25,46))
    shifts=timing.integers(-25*w.MS,25*w.MS+1,size=2)
    gen=w.rng(key,l,5,j)
    bg=w.background(gen,w.FRAMES*w.HOP)*gen.uniform(.80,1.18)
    sound=w.rng(key,l,6,j)
    shift=sound.uniform(-.015,.015)
    phase=sound.uniform(0,2*np.pi)
    return onset,shifts,bg,shift,phase

def scene(key,l,j,arm,z=3):
    if arm=='Coast':
        return make_scene_biome(key,l,j,BANDS[z])
    ids=labels(key,l,j,arm)
    onset,shifts,bg,shift,phase=weather(key,l,j)
    tones=np.stack([w.tone(f*(1+shift),phase,6*w.HOP,.115) for f in (400,900,2200)])
    rel=release(ids[0],onset,shifts,z)
    if rel is not None:
        bg[rel:rel+3*w.HOP]+=w.tone(4800*(1+shift),phase,3*w.HOP,.12)
    return w.Scene(onset,ids[0],rel,ids,bg,tones)

def release(y,onset,shifts,z):
    if y==2:return None
    b=BANDS[z]
    return onset*w.HOP+int(round(w.SR*(b.early_s,b.late_s)[y]))+int(shifts[y])

def paired_life(key,l,z,rounds):
    gain,hist=w.calibration(key,l)
    raw=np.empty((3,rounds*160,34),np.float32)
    meta=np.empty((3,rounds,3),np.int64)
    for j in range(rounds):
        onset,shifts,bg,shift,phase=weather(key,l,j)
        u=w.rng(key,l,1,j).random()
        cache={}
        for i,a in enumerate(ARMS):
            e,late,_=PRIOR[a]
            y=0 if u<e else 1 if u<e+late else 2
            if y not in cache:
                rel=release(y,onset,shifts,z)
                wave=bg.copy()
                wave[onset*w.HOP:(onset+6)*w.HOP]+=w.tone((400,900,2200)[y]*(1+shift),phase,6*w.HOP,.115)
                if rel is not None:
                    wave[rel:rel+3*w.HOP]+=w.tone(4800*(1+shift),phase,3*w.HOP,.12)
                assert np.array_equal(wave[-2*w.HOP:],bg[-2*w.HOP:])
                cache[y]=w.hear(wave,gain,hist),(y,rel or -1,onset)
            raw[i,j*160:(j+1)*160],meta[i,j]=cache[y]
        hist=bg[-2*w.HOP:].copy()
    return raw,meta

def inputs(pool,r,g,n,rounds,kind=1):
    return [pool.submit(paired_life,seed(r,kind,z,g),l,z,rounds) for z in range(4) for l in range(n)]

def sounds(base,jobs):
    # Encode by zone. No recurrent state crosses lives or arm boundaries.
    n=len(jobs)//4
    for z,b in enumerate(BANDS):
        raw,meta=zip(*(job.result() for job in jobs[n*z:n*(z+1)]))
        x=np.stack(raw,axis=1)
        y=np.stack(meta,axis=1)
        h=encode(base,x.reshape(-1,*x.shape[2:]))
        for i,a in enumerate(ARMS):
            yield z,i,Sound(h[i*n:(i+1)*n],*(y[i,:,:,j].copy() for j in range(3)),b)

