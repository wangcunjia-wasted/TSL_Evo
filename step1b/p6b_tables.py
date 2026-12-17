"""Read-only tables for the paired Pilot 6B development evaluations."""
from pathlib import Path
from statistics import mean,median
from collections import defaultdict
import csv
import json

ROOT=Path(__file__).resolve().parent/'runs'/'pilot6b'
ARMS='ABCD'
POINTS=[0,40,80,120,160,200,240,256,'confirm']
def read(f):
    return json.loads((ROOT/f).read_text(encoding='utf-8'))
def extract():
    data=defaultdict(list)
    for rep in range(3):
        for t in POINTS:
            doc=read(f'r{rep}/'+('confirmation.json' if t=='confirm' else f'exam_{t}.json'))
            for k,x in doc['groups'].items():
                for i,seat in enumerate(x['seats']):
                    data[k,t].append(dict(**seat,rep=rep,slot=i+1,pond=x['pond']['by_seat'][i]))
    return data

def events(xs,kind,key,j=0):
    return sum(x['probe'][kind][key][j] for x in xs)
def pct(x):return f'{100*x:.2f}%'
def fixed(x):return f'{x:.3f}'
def sign(x,kind='late'):
    a,b=x['probe'][kind]['diff']
    return '+' if a>0 and b>0 else '-' if a<0 and b<0 else '?'
def early(x):return x['role']=='early'
def subset(xs,r):return [x for x in xs if x['rep']==r]
def match(xs,ys):
    assert len(xs)==len(ys)==24
    for x,y in zip(xs,ys):
        assert (x['rep'],x['slot'],x['line'])==(y['rep'],y['slot'],y['line'])
        yield x,y

def summarize(xs):
    z=[max(x['probe']['z']) for x in xs]
    d=dict(n=len(xs),median_z=median(z),mean_z=mean(z),
           solo=sum(x['clued']['survival'] for x in xs),pond=sum(x['pond'] for x in xs),
           net=mean(x['clued']['net'] for x in xs),
           qualified=sum(x['qualified'] for x in xs),specialists=sum(map(early,xs)),
           late_capable=sum(x['paired']['late_capable'] for x in xs))
    for kind in ('early','late'):
        total=sum(x['probe'][kind]['events'] for x in xs)
        d[kind+'_events']=total
        d[kind+'_pos']=sum(sign(x,kind)=='+' for x in xs)
        d[kind+'_neg']=sum(sign(x,kind)=='-' for x in xs)
        d[kind+'_recall']=mean(x['clued'][kind] for x in xs)
        d[kind+'_best']=max(x['clued'][kind] for x in xs)
        for i,key in enumerate(('target','empty','none')):
            for field in ('requests','hits','cooldown'):
                d[f'{kind}_{field}_{key}']=events(xs,kind,field,i)
            if i:
                for field in ('above','below'):
                    d[f'{kind}_{field}_{key}']=events(xs,kind,field,i-1)
    return d

def main():
    data=extract()
    results=read('summary.json')
    lines=['# Pilot 6B 复核附表','','表内席位按重复及实验臂分组。重复 0、1、2 独立，组内八席共享声景。第 256 代两条分支继承同一第 240 代祖先。所有新卷均保持席位不变。']
    out=lines.append
    def table(headers,rows):
        out('')
        out('| '+' | '.join(headers)+' |')
        out('| '+' | '.join(['---']*len(headers))+' |')
        for row in rows:out('| '+' | '.join(map(str,row))+' |')
        out('')
    stats=[]
    for (k,t),xs in data.items():
        assert len(xs)==24
        for r in [0,1,2,'all']:
            stats.append(dict(group=k,exam=t,rep=r,**summarize(xs if r=='all' else subset(xs,r))))
    with (ROOT/'aggregate.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    for suffix,title in [('_stop','停迁'),('','续迁')]:
        out('## 第 256 代'+title+'组')
        out('')
        out('每行 8 席。双卷合格按第 23 节单独生存和提示依赖筛选，未含干预。早专要求两卷均为早食专食。其余指标为同席新卷。独享与池内存活分母均为 64。池内未领指真实退出后无人领到的晚食轮。')
        rows=[]
        for r in range(3):
            for a in ARMS:
                k=a+'3'+suffix
                x=results[r]['groups'][k]
                p=x['confirmed']['pond']
                s=summarize(subset(data[k,'confirm'],r))
                both=sum(early(u) and early(v) for u,v in match(data[k,256],data[k,'confirm']) if u['rep']==r)
                rows.append([r,a,len(x['qualified']),both,len(x['late_ok']),len(x['dual']),fixed(s['net']),
                     pct(s['early_recall']),pct(s['late_recall']),pct(s['late_best']),s['solo'],s['pond'],p['extinct'],
                     str(p['late']['unclaimed'])+'/'+str(p['late']['events'])])
        table(['重复','臂','双卷合格','早专','晚食通过','双延迟','独享净收益','早召回','晚召回','最高晚召回','独享活','池内活','全灭生数','池内未领'],rows)
        out('### '+title+'组的提示方向与开阀')
        out('')
        out('每臂 24 席。门值为各席 8 单元运行中位数的最大值，再取跨席中位数。正和负要求目标相对空轮提示、相对无提示两个平均分差均同号，余者归入分歧。两卷同正或同负须同一席在两卷同时满足。请求、冷却损失、命中均为新卷晚食轮的席次计数。')
        rows=[]
        for a in ARMS:
            k=a+'3'+suffix
            xs=data[k,'confirm']
            d=summarize(xs)
            paired=list(match(data[k,256],xs))
            rows.append([a,fixed(d['median_z']),d['early_pos'],d['late_pos'],d['late_neg'],
                         24-d['late_pos']-d['late_neg'],*[sum(sign(x)==sign(y)==v for x,y in paired) for v in ('+','-')],
                         d['late_events'],d['late_requests_target'],d['late_cooldown_target'],d['late_hits_target']])
        table(['臂','门值','早正','晚正','晚负','分歧','两卷晚正','两卷晚负','晚窗','请求','被挡','命中'],rows)
    out('## 预选停迁代表和干预')
    out('')
    out('代表仅按训练时排名、迁入史、海岸出生代选择。通过要求初卷达标、变空白存活且净收益为正、假清动作不变、全清消除配对差异。同席复核另要求新卷达标。空缺表示按协议无代表或未触发干预。')
    rows=[]
    ctrl=[]
    for r,res in enumerate(results):
        blocks=read(f'r{r}/controls.json')
        for a in ARMS:
            l=res['groups'][a+'3_stop']['local']
            if l is None:rows.append([r,a]+['—']*9)
            else:rows.append([r,a,l['slot'],l['arrival'].split('/')[1],l['birth'],fixed(l['net']),l['alive'],fixed(l['confirm_net']),
                              l['confirm_alive'],'是' if l['passed'] else '否','是' if l['replicated'] else '否'])
        for k,b in blocks.items():
            ctrl.append([r,b['group'],b['slot']+1,*[fixed(b[v]['net']) for v in ['normal','sham','gated','all','gap']],
                        b['gap']['survival'],b['sham']['changed_actions'],b['paired']['all']['max_score_gap']])
    table(['重复','臂','席','迁入代','出生代','初卷净','初卷活','新卷净','新卷活','通过','同席复核'],rows)
    if ctrl:
        table(['重复','组','席','正常净','假清净','单清净','全清净','变空白净','变空白活','假清动作改变','全清最大配对差'],ctrl)
    else:out('没有触发干预的候选。')
    out('## 共同主段的海岸变化')
    out('')
    out('每行汇总同代同臂的三套独立重复。第 0 代三个多尺度臂完全相同。不同代使用独立声景，不能将群体均值变化解读为同一基因的变化。')
    rows=[]
    for t in POINTS[:-2]:
        for a in ARMS:
            d=summarize(data[a+'3',t])
            rows.append([t,a,fixed(d['median_z']),d['late_pos'],d['late_neg'],pct(d['early_recall']),pct(d['late_recall']),
                         pct(d['late_best']),d['late_capable'],fixed(d['net']),d['solo'],d['pond']])
    table(['代','臂','门值','晚正','晚负','早召回','晚召回','最高晚召回','晚食达标','净收益','独享活','池内活'],rows)
    (ROOT/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(len(stats),'aggregate rows;',len(ctrl),'interventions')
if __name__=='__main__':
    main()
