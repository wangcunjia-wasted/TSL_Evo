"""Render detailed, one-based P5 tables from the independently checked summary."""
from coast_summary import read, RUN, ARMS
from statistics import mean

ROLES={'dual':'双','early':'早','late':'晚','mixed':'混','not_qualified':'未','silent':'静'}


def fmt(x):
    return f'{x:+.4f}'


def pct(x):
    return f'{x:.1%}'


def tables(summary):
    out=['# Pilot 5 数据附表','',
         '席位从 1 起编号。每一行的早、晚召回和净收益均按完整百轮计算，死亡后不再参与真实分食。独立卷只做诊断。每个重复内的席位共享声景，不能当作独立重复。','',
         '三组分别为 C0 独享、C1 固定七名对手、C2 八席共同演化。角色缩写中，早、晚为专食，双为双延迟，静为未开阀，未为未达生存或误开要求，混为其余。角色标签按每张卷单独判定。','',
         '## 逐检查点的八席表现','',
         '原环境存活按组内实际分食计算，C1 只统计八次分开试验的目标席位。单独存活按原版海岸独享计算。末列为通过晚食能力门槛的席位。','',
         '|重复|组|代或卷|逐席角色|单独平均净收益|平均早召回|平均晚召回|最高晚召回|单独存活 /64|原环境存活 /64|晚食达标席|',
         '|---|---|---|---|---:|---:|---:|---:|---:|---:|---|']
    rows=[(d['rep'],a,d['groups'][a]) for d in summary['p5'] for a in ARMS]
    for r,a,d in rows:
        for g,v in [*d['checkpoints'].items(),('复核',d['confirm'])]:
            m=v['means']
            roles=' '.join(ROLES[x['role']] for x in v['seats'])
            late=','.join(map(str,v['late_pass'])) or '—'
            out.append(f"|{r}|{a}|{g}|{roles}|{fmt(m['net'])}|{pct(m['early'])}|{pct(m['late'])}|{pct(v['max_late'])}|{v['solo_alive']}|{v['pond']['alive']}|{late}|")
    out+=['','## C2 真实分食','',
          '无人存活是百轮结束时全池死亡的声景数。无人领取统计每种食物释放后无活体成功捕获的次数。剩余能量包括无人领取，以及少于四席捕获、每席封顶 10 点后被丢弃的部分。','',
          '|重复|卷|每条生命剩余席数|无人存活 /8|早无人领取|晚无人领取|早剩余能量|晚剩余能量|',
          '|---|---|---|---:|---:|---:|---:|---:|']
    for r,a,d in rows:
        if a!='C2':
            continue
        for k,v in [('起点',d['checkpoints']['0']),('末代',d['checkpoints']['240']),('复核',d['confirm'])]:
            p=v['pond']
            e,l=p['early'],p['late']
            out.append(f"|{r}|{k}|{', '.join(map(str,p['alive_by_life']))}|{8-p['any_alive']}|{e['unclaimed']}/{e['events']}|{l['unclaimed']}/{l['events']}|{e['unused']:.0f}|{l['unused']:.0f}|")
    out+=['','## 逐席配对三卷','',
          '每组第 240 代正常提示、随机早晚与完全独立的单独收益列在一起。标记「晚」和「净」按第 240 代晚召回、净收益最大值选取，并列取最前席。复核保持原席位。超单类为每条生命与理想早、晚纯专食者中较高收益的差，再取八生平均。','']
    for r,a,d in rows:
        s=d['checkpoints']['240']
        out += [f'### 重复 {r} · {a}','','|席位|卷|角色|早召回|晚召回|空轮误开|存活 /8|正常|随机早晚|完全独立|胜随机 /8|超单类|',
                '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for i in range(1,9):
            mark=('晚' if s['best_late']==i else '')+('净' if s['best_net']==i else '')
            for k,v in [('末代',s),('复核',d['confirm'])]:
                x=v['seats'][i-1]
                c=x['clued']
                out.append(f"|{i} {mark}|{k}|{ROLES[x['role']]}|{pct(c['early'])}|{pct(c['late'])}|{pct(c['false_open'])}|{c['survival']}|{fmt(c['net'])}|{fmt(x['swap']['net'])}|{fmt(x['indep']['net'])}|{x['paired']['wins']}|{fmt(x['paired']['above_ideal'])}|")
        out.append('')
    out+=['## 训练中的候选与选中者','',
          '每格覆盖 40 代。收益是逐席替换后全部居民的反事实均值。晚命中数量按留存者的完整反事实账本统计，含重复尝试，不作为学会晚食的标准。','',
          '|重复|组|截至代|平均收益|真实存活比例|晚命中总次数|','|---|---|---:|---:|---:|---:|']
    for r,a,d in rows:
        for q in d['training_40']:
            out.append(f"|{r}|{a}|{q['end']}|{fmt(q['mean_net'])}|{pct(q['alive_fraction'])}|{q['hits_late']}|")
    return '\n'.join(out)+'\n'


if __name__=='__main__':
    p=RUN/'pilot5_tables.md'
    p.write_text(tables(read(RUN/'pilot5_summary.json')),encoding='utf8')
