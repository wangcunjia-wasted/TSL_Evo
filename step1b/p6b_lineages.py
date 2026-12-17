"""Exploratory founder counts for saved 6B populations. No simulation or model calls."""
from collections import Counter
from pathlib import Path
import csv
import json
import numpy as np

ROOT=Path(__file__).resolve().parent/'runs'/'pilot6b'

def inspect(folder):
    lineage={}
    history=[]
    for g in range(257):
        with np.load(folder/f'g{g:02d}.npz',allow_pickle=False) as data:
            state=json.loads(data['log'].item())['records']
        for k,r in state.items():
            ids=[]
            for s in r['line']:
                who=s['id']
                parent=s['parent']
                if not parent:
                    assert '/0/' in who
                    founder=who
                else:
                    founder=lineage[parent]
                assert lineage.setdefault(who,founder)==founder
                ids.append(founder)
            counts=Counter(ids)
            assert len(ids)==8
            history.append(dict(rep=int(folder.name[1:]),g=g,group=k,n=len(counts),dominant=max(counts.values()),
                                founders=' '.join(ids)))
    final=json.loads((folder/'chains.json').read_text(encoding='utf-8'))
    for k,v in final.items():
        assert [p[0] for p in v]==next(x['founders'] for x in history if x['group']==k and x['g']==256).split()
    return history

def report(rows):
    lines=['# Pilot 6B 创始谱系追踪','','这是演化完成后增加的探索性分析。每个创始个体由出生区和第 0 代基因编号标识。沿每次迁入和本地变异的实际亲代回溯，不按相似行为推定同源。单祖后代仍可继续分化。','',
           '前 7 列代数和末代列均给出八席对应的不同创始个体数。末段单祖起点指沿该分支回看，直到末代一直由同一位创始者的后代占满八席的最早代数。第 240 代及以前两条分支共用历史。编号从 0 开始。','',
           '|重复|臂|0|40|80|120|160|200|240|256 停|256 续|单祖起点 停 / 续|停迁创始者 × 席数|',
           '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    index={(v['rep'],v['group'],v['g']):v for v in rows}
    for rep in range(3):
        for arm in 'ABCD':
            base=arm+'3'
            v=[index[rep,base,t]['n'] for t in range(0,241,40)]
            counts=[]
            starts=[]
            for suffix in ['_stop','']:
                s=[index[rep,base+(suffix if t>240 else ''),t]['founders'].split() for t in range(257)]
                c=Counter(s[-1])
                counts.append(len(c))
                if suffix:
                    desc='、'.join(f'{i} × {n}' for i,n in sorted(c.items()))
                starts.append(str(1+max(t for t in range(256) if s[t]!=s[-1])) if len(c)==1 else '—')
            lines.append('| '+' | '.join(map(str,[rep,arm]+v+counts+[' / '.join(starts),desc]))+' |')
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    rows=[x for r in range(3) for x in inspect(ROOT/f'r{r}')]
    assert len(rows)==3*(257*16+16*4)
    with (ROOT/'founders.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    table=report(rows)
    (ROOT/'founders.md').write_text(table,encoding='utf-8')
    print(table)
