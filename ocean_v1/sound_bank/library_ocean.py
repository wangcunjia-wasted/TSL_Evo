"""Opt-in source selection for M0/M1. Historical physics runs stay unchanged."""
from pathlib import Path
import json, sys
import soundfile as sf
import numpy as np

ROOT=Path(__file__).resolve().parent
RATE=16000
PACKS={
    "wild": ("orca_lab","thunder_dry","dawn_60","jungle_night","underwater","dawn_32"),
    "steel": ("golden_gate","dam","dem_tmetro","dem_tbus","dem_straffic","dem_pstation"),
    "contrast": ("howlers","thunder_dry","ants","brooklyn","orca_lab","dem_nriver"),
    "events": ("calving","blue","tremor","bloop","humpback","fish")
}

def catalog():
    bank=json.loads((ROOT/'bank.json').read_text('utf8'))
    return {r['id']:r for r in bank['records']}

def envelopes(pack, frames, start_frame=0, allow_events=False):
    """Return non-looped causal amplitude drives (T,6,32), as in ocean.make_drive."""
    if frames<1 or start_frame<0 or not all(isinstance(n,int) for n in (frames,start_frame)):
        raise ValueError('integer frame range required')
    rows=catalog()
    ids=PACKS[pack] if isinstance(pack,str) else tuple(pack)
    if len(ids)!=6 or len({rows[i]['item'] for i in ids})!=6:
        raise ValueError('require six different source items')
    sys.path.insert(0,str(ROOT.parents[2]/'TSL/experiments/audio_fast_weights_v1'))
    from balanced_frontend import extract, HOP, WIN
    result=[]
    for key in ids:
        r=rows[key]
        if r['kind']=='event' and not allow_events:
            raise ValueError('event-only audio: opt in with allow_events=True')
        end=(start_frame+frames)*HOP
        if end>r['frames']:
            raise ValueError('no looping, insufficient duration: '+key)
        first=max(0,start_frame-(WIN+HOP-1)//HOP)
        x,sr=sf.read(ROOT/r['audio'],start=first*HOP,stop=end)
        if sr!=RATE or len(x)!=end-first*HOP or x.ndim!=1:raise ValueError(key)
        p=np.maximum(np.exp(extract(x)[-frames:,:32].astype(float))-1e-6,0)
        result.append(np.sqrt(p/(0.0005+p.sum(1,keepdims=True))))
    return np.stack(result,axis=1)

