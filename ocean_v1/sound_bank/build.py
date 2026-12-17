"""Prepare mono PCM16 at 16 kHz without clip-wise gain or seam artifacts."""
from pathlib import Path
from math import gcd
import json, sys, os, math
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from fetch import ROOT, path, manifest, digest, verify

RATE=16000
OUT=ROOT/'pcm16'
DEV=ROOT.parents[1]/'real_tsl/data'
WEB=ROOT.parents[2]/'TSL/datasets_web/web_audio_manifest_v2.json'
LOCK=ROOT/'bank.json'
def convert(src,dest):
    # Whole seconds keep the rational sampling grid aligned. Read a 1 s
    # margin on each side; filter context is substantially shorter than that.
    temp=dest.with_suffix('.partial.wav')
    with sf.SoundFile(src) as f, sf.SoundFile(temp,'w',RATE,1,subtype='PCM_16') as out:
        sr=f.samplerate
        if not 1000<=sr<=384000 or not 1<=f.channels<=8 or len(f)<1:raise ValueError(src)
        step=sr*15
        common=gcd(RATE,sr)
        carry=np.empty(0)
        read_to=0
        for n in range(0,len(f),step):
            lo=max(0,n-sr)
            hi=min(len(f),n+step)
            end=min(hi+sr,len(f))
            x=np.concatenate((carry,f.read(end-read_to,always_2d=True).mean(1)))
            read_to=end
            carry=x[hi-sr-lo:].copy()
            if len(x)!=end-lo or not np.isfinite(x).all():raise ValueError('bad decoding '+str(src))
            z=resample_poly(x,RATE//common,sr//common)
            start=(n-lo)*RATE//sr
            count=((hi-n)*RATE+sr-1)//sr
            out.write(z[start:start+count])
        if out.tell()!=(len(f)*RATE+sr-1)//sr: raise ValueError('length mismatch')
    temp.replace(dest)

def metrics(p):
    peak=ss=0.
    clipped=n=0
    levels=[]
    with sf.SoundFile(p) as f:
        if (f.channels,f.samplerate,f.subtype)!=(1,RATE,'PCM_16'):raise ValueError(p)
        for y in f.blocks(blocksize=RATE):
            a=np.abs(y)
            n+=len(a)
            peak=max(peak,float(a.max()))
            clipped+=np.count_nonzero(a>=32767/32768)
            ss+=float(y@y)
            levels.append(np.mean(y**2))
    if ss==0 or n==0:raise ValueError('silent '+str(p))
    db=10*np.log10(np.maximum(levels,1e-12))
    return dict(frames=n,seconds=n/RATE,peak=peak,rms_dbfs=round(10*math.log10(ss/n),3),
                near_clip_share=clipped/n,quiet_1s_share=float(np.mean(db<-65)),
                range_db=round(float(np.percentile(db,95)-np.percentile(db,5)),2),
                loudest_s=int(np.argmax(db)),sha256=digest(p))

def existing():
    d=json.loads((DEV/'demand_16k/demand_sample_manifest.json').read_text('utf-8-sig'))
    names='运动场 城市公园 河流 食堂 交通枢纽 城市广场 街道车流 公交车内 私家车内 地铁车内'.split()
    codes='NFIELD NPARK NRIVER PCAFETER PSTATION SPSQUARE STRAFFIC TBUS TCAR TMETRO'.split()
    if sorted(i['scene_code'] for i in d['entries'])!=sorted(codes):raise ValueError('unexpected scenes')
    for i in d['entries']:
        assert i['split']=='field_dev_sample'
        code=i['scene_code']
        src=DEV/'demand_16k'/('demand_'+code.lower()+'_ch01.wav')
        info=metrics(src)
        assert info['sha256']==i['wav_sha256']
        yield dict(id='dem_'+code.lower(),item=i['source_id'],label=names[codes.index(code)],
                   kind='legacy',credit='DEMAND · '+code,source=d['zenodo_url'],license=i['license'],
                   audio=Path(os.path.relpath(src,ROOT)).as_posix(),source_rate=RATE,**info)

def inventory():
    data=json.loads(WEB.read_text('utf-8-sig'))
    summary={}
    # Do not resolve, open, copy or publish file paths from this manifest.
    for k,rows in data.items():
        if not isinstance(rows,list):continue
        for r in rows:
            label=k+'/'+r.get('split','unclassified')
            s=summary.setdefault(label,{'count':0,'seconds':0})
            s['count']+=1
            s['seconds']=round(s['seconds']+r['duration'],3)
    return summary

def main():
    OUT.mkdir(exist_ok=True)
    known={r['id']:r for r in json.loads(LOCK.read_text('utf8'))['records']} if LOCK.exists() else {}
    deny=''.join(p.read_text('utf-8-sig') for p in DEV.glob('*manifest*.json')).casefold()
    records=list(existing())
    missing=[]
    for r in manifest():
        src=path(r)
        if not src.exists():
            missing.append(r['id'])
            continue
        verify(src,r)
        target=OUT/(r['id']+'.wav')
        raw_hash=digest(src)
        if r['id'] in known and known[r['id']]['original_sha256']!=raw_hash:
            raise ValueError('source changed '+r['id'])
        if raw_hash in deny:raise ValueError('blocked original')
        if not target.exists() or r['id'] not in known or known[r['id']]['sha256']!=digest(target):
            convert(src,target)
        qc=metrics(target)
        srcinfo=sf.info(src)
        if qc["frames"]!=math.ceil(srcinfo.frames*RATE/srcinfo.samplerate):raise ValueError("truncated output")
        if qc['sha256'] in deny:raise ValueError('blocked derived recording')
        meta=sf.info(src)
        records.append(dict(**r,audio=target.relative_to(ROOT).as_posix(),source_rate=meta.samplerate,
                            channels=meta.channels,original_sha256=raw_hash,**qc))
        print(r['id'],round(qc['seconds'],1),meta.samplerate,round(qc['near_clip_share'],6),round(qc['rms_dbfs'],1),flush=True)
    if len({r['sha256'] for r in records})!=len(records):raise ValueError('duplicate audio')
    if missing:raise ValueError('missing files '+repr(missing))
    lock=LOCK.with_suffix('.tmp')
    lock.write_text(json.dumps(dict(version='ocean_dev_v1',sample_rate=RATE,
        use='development only, exclude from independent validation',records=records,
        reference_only=inventory()),ensure_ascii=False,indent=2),'utf8')
    lock.replace(LOCK)

if __name__=='__main__':main()
