"""Build an offline reader of the audited seat data, with no external scripts."""
import csv
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent/'runs'/'pilot6b'


def package():
    data={}
    with (ROOT/'seats.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            run=data.setdefault(r['rep'],{})
            group=run.setdefault(r['group'],{})
            rows=group.setdefault(r['exam'],[])
            o={k:float(r[k]) for k in ('slot','net','early','late','survival','max_z','pond_alive',
               'early_vs_none','early_vs_empty','late_vs_none','late_vs_empty','late_requests_target',
               'late_cooldown_target','late_events','false_open','rank','pond_net','swap','indep')}
            o.update(role=r['role'],local=r['local_rep']=='True',identity=r['id'])
            rows.append(o)
    return data


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>海岸实验 6B · 门控与提示</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f4;color:#14323a;font:15px/1.6 'Microsoft YaHei',sans-serif}
main{max-width:1140px;margin:32px auto;padding:0 14px}h1{font-size:clamp(23px,4vw,38px);line-height:1.35;margin:6px 0}
p,h2{margin:8px 0}h2{font-size:19px}.overline{font-weight:bold;color:#057263;letter-spacing:2px}
nav{display:flex;gap:15px;flex-wrap:wrap;margin:14px 0}select{font:inherit;border:1px solid #adc6c1;border-radius:5px;padding:4px 8px;background:white;color:#154e52}
section{background:white;border-radius:12px;padding:16px;margin-bottom:16px;border:1px solid #d9e4e1}
.note{font-size:13px;color:#456165}.overflow{overflow:auto}table{border-collapse:collapse;font-size:14px;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:8px;text-align:right;border-bottom:1px solid #e5edeb}td:first-child,th:first-child{text-align:left}th{background:#f3f6f4}
tr.chosen{background:#e1f3ea}.line{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:16px}
strong{color:#075d59}button{font:inherit;background:#eff6f4;border:1px solid #c0dad4;border-radius:5px;padding:2px 12px;color:#114945;cursor:pointer}
#legend span{display:inline-block;margin-right:15px;font-weight:bold}svg{display:block;width:100%;height:auto}svg text{font-size:12px;fill:#3c525a}
</style>
<main>
<div class="overline">TSL EVO　 /　 PILOT 6B　 /　开发声景</div>
<h1>门控变慢后，晚提示如何影响开阀？</h1>
<p>比较三套独立演化。每张卷包含八条生命，每生一百轮。图表只展示海岸 B3 的冻结居民。</p>
<nav><label>重复 <select id="rep"><option>0</option><option>1</option><option>2</option></select></label>
<label>末段分支 <select id="branch"><option value="_stop">停迁</option><option value="">续迁</option></select></label>
<label>检查点 <select id="exam"><option>0</option><option>40</option><option>80</option><option>120</option><option>160</option><option>200</option><option>240</option><option>256</option><option value="confirm" selected>新卷复核</option></select></label></nav>
<section><h2>八席均值随代数的变化</h2>
<div id="legend"></div>
<div class="line"><div><b>最慢单元的保留门中位数</b><div id="gate"></div></div>
<div><b>晚窗分数差相对无提示音</b><div id="sign"></div></div>
<div><b>独享考场早食召回率</b><div id="early"></div></div>
<div><b>独享考场晚食召回率</b><div id="late"></div></div></div>
<p class="note">横轴为检查点，末列“新”用另一批声景复核同一批第 256 代个体。线条连接群体均值，不能据此追踪单一祖先。分数差的正负表示提示使模型更倾向于请求或保持沉默，数值大小会受动作头尺度影响。</p></section>
<section><h2 id="title"></h2>
<div class="overflow"><table><thead><tr><th>实验臂</th><th>最大门值均值</th><th>晚窗分差</th><th>有请求</th><th>冷却挡住</th><th>早召回</th><th>晚召回</th><th>独享净收益</th><th>独享活 /64</th><th>池内活 /64</th></tr></thead><tbody id="arms"></tbody></table></div>
<p class="note">点击组名查看下表。请求率和冷却损失都以全部晚食轮作分母。命中与收益均使用固定百轮反事实账本，真实池内存活按死亡退出重放。</p></section>
<section><h2 id="armTitle"></h2><div class="overflow"><table><thead><tr><th>席位</th><th>角色</th><th>最大门值</th><th>晚窗差 / 空轮</th><th>晚窗差 / 无音</th><th>早召回</th><th>晚召回</th><th>误开</th><th>正常收益</th><th>随机早晚</th><th>独立提示</th><th>独享活</th><th>池内活</th></tr></thead><tbody id="seats"></tbody></table></div>
<p class="note">星号标记按训练排序选出的停迁后当地代表。每席存活分母是 8。各组独享考场的每份食物均得 10 点。原池按实际资源量分食，不能只看跨组原池分数判断能力。</p></section>
</main>
<script>
const db=__DATA__, arms=['A','B','C','D'], times=['0','40','80','120','160','200','240','256','confirm'],colors=['#116b91','#d26c13','#08765e','#8753a0'];
const label=['A 多尺度 64/80/80/80','B 多尺度 64/80/80/36','C 多尺度 64/36/36/36','D 原版 64/36/36/36'];
const el=id=>document.getElementById(id),pct=x=>(x*100).toFixed(1)+'%',sign=x=>(x>0?'+':'')+x.toFixed(4),z=x=>x.toFixed(3);
const role={silent:'静默',early:'早食',late:'晚食',dual:'双延迟',mixed:'混合',not_qualified:'未达标'};
let selected=2;
function get(i,t){return db[el('rep').value][arms[i]+'3'+(['256','confirm'].includes(t)?el('branch').value:'')][t]}
const sum=(arr,key)=>arr.reduce((s,x)=>s+x[key],0),avg=(a,k)=>sum(a,k)/a.length;
function plot(id,key,unit){
 let series=arms.map((a,i)=>times.map(t=>avg(get(i,t),key))),lo=0,hi=1;
 if(id==='sign'){lo=Math.min(-.005,...series.flat());hi=Math.max(.005,...series.flat())}
 if(id==='late')hi=Math.min(1,Math.max(.01,1.1*Math.max(...series.flat())));
 let x=i=>57+i*46,y=v=>16+130*(hi-v)/(hi-lo),svg='<svg viewBox="0 0 448 180">';
 for(let v of [hi,lo,lo<0?0:hi/2]){svg+='<path d="M52 '+y(v)+'H434" stroke="'+(v===0?'#8ea7a3':'#e0e8e6')+'"/><text x="49" text-anchor="end" y="'+(y(v)+4)+'">'+unit(v)+'</text>'}
 times.forEach((t,i)=>{svg+='<text x="'+x(i)+'" y="167" text-anchor="middle">'+(i===8?'新':t)+'</text>'});
 series.forEach((s,j)=>{svg+='<polyline fill="none" stroke="'+colors[j]+'" stroke-width="2" points="'+s.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>';
 s.forEach((v,i)=>svg+='<circle cx="'+x(i)+'" cy="'+y(v)+'" fill="'+colors[j]+'" r="3"><title>'+arms[j]+' '+times[i]+' '+v.toFixed(5)+'</title></circle>')});
 el(id).innerHTML=svg+'</svg>'
}
function tr(a,active=false){return '<tr class="'+(active?'chosen':'')+'">'+a.map(v=>'<td>'+v+'</td>').join('')+'</tr>'}
function draw(){
 let t=el('exam').value;
 el('title').textContent=t==='confirm'?'第 256 代同席新卷复核':'第 '+t+' 代独立卷';
 el('legend').innerHTML=label.map((l,i)=>'<span style="color:'+colors[i]+'">'+l+'</span>').join('');
 plot('gate','max_z',z);plot('sign','late_vs_none',z);plot('early','early',pct);plot('late','late',pct);
 el('arms').innerHTML=arms.map((a,i)=>{let q=get(i,t);return tr(['<button onclick="choose('+i+')">'+a+'</button>',z(avg(q,'max_z')),sign(avg(q,'late_vs_none')),pct(avg(q,'late_requests_target')),pct(avg(q,'late_cooldown_target')),pct(avg(q,'early')),pct(avg(q,'late')),sign(avg(q,'net')),sum(q,'survival'),sum(q,'pond_alive')],selected===i)}).join('');
 el('armTitle').textContent=label[selected]+' · 逐席结果';
 el('seats').innerHTML=get(selected,t).map(q=>tr([q.slot+(q.local?' *':''),role[q.role],z(q.max_z),sign(q.late_vs_empty),sign(q.late_vs_none),pct(q.early),pct(q.late),pct(q.false_open),sign(q.net),sign(q.swap),sign(q.indep),q.survival,q.pond_alive],q.local)).join('')
}
function choose(i){selected=i;draw()}
for(let k of ['rep','branch','exam'])el(k).onchange=draw;draw()
</script></html>"""


if __name__=='__main__':
    data=package()
    (ROOT/'pilot6b.html').write_text(PAGE.replace('__DATA__',json.dumps(data,allow_nan=False,separators=(',',':'))),encoding='utf8')
