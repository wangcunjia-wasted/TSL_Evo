"""Summarize sealed artifacts only. No audio or model loading."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = {'parent':'M2 父代', 'continuous':'持续训练', 'full':'完整继承', 'slow':'仅慢权重',
         'lottery':'G2 随机留种','select':'G2 择优','guided':'G3 诊断引导',
         'shuffled':'G3 打乱诊断','random_branch':'G3 随机开关','masked':'引导末代关分支'}


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def verify(path, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(path)


def stats(x, ref):
    diff = x - ref
    return dict(delta=float(diff.mean()), percent=float(100 * diff.mean()/ref.mean()),
                win=int(sum(diff<0)), tie=int(sum(diff==0)), loss=int(sum(diff>0)),
                folds=diff.reshape(3,3).mean(1).tolist(), pairs=diff.tolist())


def report(name):
    folder = ROOT / 'runs' / name
    dest = folder / 'external'
    complete = load(dest / 'complete.json')
    verify(folder / 'lock.json', complete['lock'])
    for path, sha in load(folder / 'lock.json')['outputs'].items():
        verify(folder / path, sha)
    files = sorted(complete['results'])
    assert len(files) == 9
    for path in files:
        verify(dest / path, complete['results'][path])
    dev = [load(folder / p) for p in files]
    test = [load(dest / p) for p in files]
    arms = list(dev[0]['arms'])
    assert all(d['parent']==t['parent'] and d['arms']['continuous']['curve']==d['arms']['full']['curve']
               for d,t in zip(dev,test))
    curves = {a: np.array([[g['dev'] for g in d['arms'][a]['curve']] for d in dev]) for a in arms}
    result = dict(lock=complete['lock'], parents=[d['parent'] for d in dev], groups={}, comparisons={},
                  ledger=dev[0]['ledger'], reset={}, curves={a:v.tolist() for a,v in curves.items()})
    lines = ['# Step 0 · 封存结果明细', '', '## 末代外部考卷', '',
             '误差越低越好。主指标为旧域和新域等权，域内取共同预测区间的 K0 与 K15 均值。Future 表示父代与该谱系都没训练过的类别。适应收益是 Future 的 K0 减 K15，越大越好。', '',
             '| 方案 | 主指标 | Old | Era | Future | Future K0 | Future K15 | 适应收益 | 末代有分支 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def row(*values):
        lines.append('| ' + ' | '.join(f'{x:.6f}' if isinstance(x,float) else str(x) for x in values) + ' |')
    metrics = {}
    for a, title in NAMES.items():
        val = {d:np.array([np.mean(t['scores'][a][d],axis=0) for t in test])
               for d in ('Old','Era','Future')}
        metrics[a] = m = {k:v[:,:2,1].mean(1) for k,v in val.items()}
        m['main'] = .5 * (m['Old'] + m['Era'])
        m['gain'] = val['Future'][:,0,1] - val['Future'][:,1,1]
        active = sum(int(d['arms'][a]['active']) for d in dev) if a in arms else 0
        result['groups'][a] = dict(episodes={k:v.mean(0).tolist() for k,v in val.items()},
            active=active, metrics={k:v.tolist() for k,v in m.items()})
        row(title, *[m[key].mean() for key in ('main','Old','Era','Future')],
            *val['Future'].mean(0)[:2,1], m['gain'].mean(), active)
    lines += ['', '## 配对差值', '', '左组减右组。负值表示左组误差更小。百分比以右组均值为分母。每折列给出三个种子的平均主指标差值。', '',
              '| 比较 | 主指标差 | 相对变化 | 胜/平/负 | A | B | C | Future 差 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a,b in [('guided','continuous'),('guided','parent'),('continuous','parent'),('full','continuous'),
                ('slow','continuous'),('select','lottery'),('select','continuous'),('guided','select'),
                ('random_branch','select'),('shuffled','select'),('guided','shuffled'),('guided','random_branch'),
                ('guided','masked')]:
        cmp = {k:stats(metrics[a][k], metrics[b][k]) for k in ('main','Old','Era','Future')}
        result['comparisons'][a+'-'+b] = cmp
        s = cmp['main']
        row(NAMES[a]+' − '+NAMES[b], s['delta'], f"{s['percent']:+.3f}%",
            f"{s['win']}/{s['tie']}/{s['loss']}", *s['folds'], cmp['Future']['delta'])
    lines += ['', '## 同总预算下的开发集轨迹', '',
              '| 方案 | 32 步 | 64 步 | 96 步 | 128 步 | 160 步 | 192 步 | 九条线合计秒数 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a in arms:
        durations = [d['arms'][a]['elapsed_s'] for d in dev]
        row(NAMES[a], *curves[a].mean(0), round(sum(durations),2))
    choices = [g for d in dev for g in d['arms']['select']['curve']]
    result['same_pool'] = float(np.mean([g['scores'][g['random_slot']]-g['dev'] for g in choices]))
    lines += ['', f"54 个 G2 择优候选池中，最优者相对预抽随机槽的当代开发误差平均少 {result['same_pool']:.6f}。这是筛选所用的分数，迁移能力看外部配对。", '',
              '## 重置后同类新录音', '', '三组均从相同随机权重起步，在 Future 的独立训练录音上更新。此表只测新类内适应。', '',
              '| 方案 | 0 步 | 8 步 | 32 步 |','|---|---:|---:|---:|']
    reset = {}
    for a,title in zip(('original','genes','structure'),('原始 M2','末代 G2','末代 G2 与结构')):
        reset[a] = np.array([[np.asarray(t['reset'][a][str(k)])[:2,1].mean()
                              for k in (0,8,32)] for t in test])
        result['reset'][a] = reset[a].tolist()
        row(title, *reset[a].mean(0))
    on = np.array([d['arms']['guided']['active'] for d in dev])
    change = reset['structure'][:,-1] - reset['genes'][:,-1]
    assert (change[~on]==0).all()
    if on.any():
        lines += ['', f'引导末代实际带分支的 {on.sum()} 条线中，32 步结构差均值为 {change[on].mean():+.8f}，其中 {(change[on]<0).sum()} 条误差更低。该子集由选择产生。']
    lines += ['', '## 引导组逐父代审计', '',
              '| 父代 | 主指标对持续训练差 | Future 差 | 六代分支状态 | 末代学习率与正则档 | 出生流式快权重变化次数 | 删除最大预测扰动 |',
              '|---|---:|---:|---|---|---:|---:|']
    for i,d in enumerate(dev):
        g = d['arms']['guided']
        changes = ''.join('开' if v['active'][v['chosen']] else '关' for v in g['curve'])
        row(d['parent'], *[metrics['guided'][k][i]-metrics['continuous'][k][i] for k in ('main','Future')],
            changes, list(g['genes'].values()), d['probe']['fast_changes'], d['probe']['deletion_max'])
    lines += ['', '原始分数数组依次为录音、支持数（0、15、50）、窗口（各自首秒、共同区间）。锁定摘要见同目录 lock.json。']
    (folder/'TABLES.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (folder/'results.json').write_text(json.dumps(result, indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__ == '__main__':
    report(sys.argv[1] if len(sys.argv)>1 else 'step0a')
