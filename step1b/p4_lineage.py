"""Reconstruct exact birth records, preserving which arrival first established a lineage."""
from pathlib import Path
import json
import numpy as np


def trace(path):
    cfg=json.loads((path/'config.json').read_text())
    history={}
    reps={}
    for gen in range(cfg['finish']+1):
        with np.load(path/f'g{gen:02d}.npz',allow_pickle=False) as f:
            logs=json.loads(f['log'].item())['records']
            for label,info in logs.items():
                for item in info['line']:
                    if item['parent'] and item['parent'] not in history:
                        raise ValueError('parent was not retained')
                    assert history.setdefault(item['id'],item)==item
        file=path/f'exam_{gen}.json'
        if file.exists():
            for label,row in json.loads(file.read_text())['results'].items():
                if '_B3_' not in label:
                    continue
                chain=[]
                m=row['ancestry']
                while m:
                    chain.append(m['id'])
                    m=history.get(m['parent'])
                chain.reverse()
                entries=[v for v in chain if history[v]['arrival']==v]
                reps[f'{gen}_{label}']=dict(founder=chain[0],arrivals=entries,chain=chain)
    (path/'lineage.json').write_text(json.dumps(reps,indent=2),encoding='utf8')
    for k,r in reps.items():
        if k.startswith(str(cfg['finish'])):
            print(k,r['founder'],r['arrivals'],r['chain'][-1])


if __name__=='__main__':
    trace(Path(__file__).parent/'runs'/'pilot4_g240_r0')
