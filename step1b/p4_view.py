"""Offline interactive training and paired assessment view; no remote resources."""
import json
from pathlib import Path

TEMPLATE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pilot 4 · 海岸生存记录</title>
<style>
*{box-sizing:border-box}body{background:#f4f4ef;color:#142e35;margin:0;font:15px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:1200px;padding:32px;margin:auto}h1{font-size:clamp(24px,3vw,36px);margin:8px 0;letter-spacing:-1px}
h2{font-size:20px;margin:0 0 8px}p{margin:6px 0;color:#445c61}small,button{font:inherit}
.eyebrow{letter-spacing:2px;color:#016d62;font-size:13px;font-weight:bold}
.panel{padding:24px;background:#fff;border:1px solid #dce3df;border-radius:12px;margin:22px 0}
.controls{display:flex;gap:6px;flex-wrap:wrap;margin-top:15px}button{background:#e8efec;border:none;color:#234;padding:7px 16px;border-radius:20px;cursor:pointer}
button[aria-pressed=true]{background:#153d45;color:white}.legend{display:flex;flex-wrap:wrap;gap:16px;margin:18px 0 6px;font-size:14px}
.legend i{display:inline-block;width:14px;height:4px;vertical-align:middle;margin-right:5px}
svg{width:100%;height:auto;display:block;touch-action:pan-y}input{width:100%;accent-color:#176d63}
#readout{font-variant-numeric:tabular-nums;min-height:28px}
table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{text-align:right;padding:10px 12px;border-bottom:1px solid #e1e7e3;font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}
th{color:#53656a;font-size:13px}.scroll{overflow-x:auto}strong{color:#006b5b}.dim{font-size:13px}
@media(max-width:700px){main{padding:14px}.panel{padding:14px}svg{min-width:650px}}
</style>
<main><div class="eyebrow">TSL EVO　/　PILOT 04</div>
<h1>迁入海岸后，能否靠自己活下来？</h1>
<p>240 代演化 · 16 代停迁验证 · 1 套配对演化种子。每轮净收益为 0 时收支平衡，始终不开阀时为 −1。</p>
<section class="panel"><h2>各区训练冠军的每轮净收益</h2>
<p>曲线显示过去 8 代均值。拖动滑块查看单代原始值。停迁组与续迁组在第 240 代共用同一种群。</p>
<div class="controls" id="zones"></div><div class="legend" id="legend"></div>
<div class="scroll"><svg id="plot" viewBox="0 0 1040 330" role="img" aria-label="按代显示各优化器净收益"></svg></div>
<input type="range" aria-label="查看代数" min="1" max="256" value="240" id="cursor"><div id="readout"></div></section>
<section class="panel"><h2>海岸复评 · 全部冠军重听相同的八条生命</h2>
<p>每格依次为每轮净收益、活满百轮的生命数。使用额外配对声景，方便比较代数变化。下方独立三卷用于正式判断。</p>
<div class="scroll"><table id="matched"></table></div></section>
<section class="panel"><h2>独立三卷 · 海岸</h2><p>随机早晚卷保留有无食物的信息。完全独立卷切断提示身份与食物的对应关系。</p>
<div id="checkpoints" class="controls"></div><div class="scroll"><table id="exams"></table></div>
<p class="dim">净收益按完整百轮反事实账本计算。存活以真实死亡时刻为准。“当地后代”仅列停迁后产生、具有迁入祖先且入选的最高排名代表。P2 只跑到第 40 代。</p></section>
</main>
<script>
const D=__DATA__,get=id=>document.getElementById(id),T=[40,80,160,240,256],K=['elite','rank','p2'],L=['精英截断','秩加权','无门控 P2'],C=['#007a68','#bb5319','#7453b2'];
let region=3;
function buttons(id,opts,selected,fn){get(id).innerHTML='';opts.forEach(([k,text])=>{let b=document.createElement('button');b.textContent=text;b.setAttribute('aria-pressed',k===selected);b.onclick=()=>{for(const x of get(id).children)x.setAttribute('aria-pressed',false);b.setAttribute('aria-pressed',true);fn(k)};get(id).append(b)})}
const key=(i,z,s)=>K[i]+'_B'+z+'_'+s;
function items(z){let a=[[0,'on',C[0]],[1,'on',C[1]],[2,'on',C[2]]];if(z===3)a.push([0,'off','#70848c'],[1,'off','#a1998d'],[0,'stop','#1240a6'],[1,'stop','#b12866']);return a.map(([i,s,c])=>[key(i,z,s),L[i]+(s==='off'?' · 未迁入':s==='stop'?' · 停迁':''),c])}
function fmt(v){return v==null?'—':(v>0?'+':'')+v.toFixed(3)}
const X=g=>55+g*953/256,Y=v=>268-(v+1.25)*85;
function draw(z){region=z;let xml='',legend='';
for(let v of [-1,0,1,2]){xml+='<path d="M55 '+Y(v)+'H1008" stroke="'+(v===0?'#87a09a':'#e6ebe9')+'"/><text x="42" y="'+(Y(v)+5)+'" text-anchor="end" fill="#53656a">'+v+'</text>'}
for(let t of [1,40,80,120,160,200,240,256]){xml+='<text x="'+X(t)+'" y="307" text-anchor="middle" fill="#53656a">'+t+'</text>'}
xml+='<path d="M'+X(240)+' 10V280" stroke="#627b7c" stroke-dasharray="4,5"/>';
for(let [k,label,c] of items(z)){let d='',buf=[];for(let t=1;t<=256;t++){let v=D.train[t][k];if(v==null)continue;buf.push(v);if(buf.length>8)buf.shift();let m=buf.reduce((a,b)=>a+b,0)/buf.length;d+=(d?'L':'M')+X(t)+' '+Y(m)}
xml+='<path fill="none" stroke-width="2.6" stroke="'+c+'" d="'+d+'" '+(k.endsWith('off')?'stroke-dasharray="6,5"':'')+'/>';legend+='<span><i style="background:'+c+'"></i>'+label+'</span>'}
get('plot').innerHTML=xml+'<path id="marker" stroke="#234" opacity=".4"/>';get('legend').innerHTML=legend;read()}
function read(){let t=+get('cursor').value;get('marker').setAttribute('d','M'+X(t)+' 10V280');get('readout').textContent='第 '+t+' 代　'+items(region).filter(([k])=>D.train[t][k]!=null).map(([k,l])=>l+' '+fmt(D.train[t][k])).join('　')}
get('cursor').oninput=read;
get('plot').onpointermove=e=>{let r=get('plot').getBoundingClientRect();get('cursor').value=Math.round(((e.clientX-r.left)*1040/r.width-55)*256/953);read()};
buttons('zones',[[0,'B0 浅海'],[1,'B1 浅滩'],[2,'B2 潮间带'],[3,'B3 海岸']],3,draw);draw(3);
const row=(xs,h='td')=>'<tr>'+xs.map(x=>'<'+h+'>'+x+'</'+h+'>').join('')+'</tr>';
get('matched').innerHTML=row(['训练冠军',...T.map(t=>'第 '+t+' 代')],'th')+items(3).map(([k,l])=>row([l,...T.map(t=>{let q=D.matched[k]?.[t];return q?fmt(q.net)+' · '+q.survival+'/8':'—'})])).join('');
function check(t){let a=row(['海岸代表','正常提示','随机早晚','完全独立','存活','早召回','晚召回','空轮误开'],'th');for(let [k,l] of items(3)){for(let x of ['','_local']){let q=D.exam[t][k+x];if(!q)continue;let c=q.clued;a+=row([l+(x?' · 当地后代':''),fmt(c.net),fmt(q.swap.net),fmt(q.indep.net),c.survival+'/8',...[c.early,c.late,c.false_open].map(v=>(v*100).toFixed(1)+'%')])}}get('exams').innerHTML=a}
buttons('checkpoints',T.map(t=>[t,'第 '+t+' 代']),256,check);check(256);
</script></html>"""


def build(path):
    data=json.loads((path/'pilot4_results.json').read_text())
    matched=json.loads((path/'matched.json').read_text())['results']
    exam={t:{k:{m:q[m] for m in ('clued','swap','indep')} for k,q in d['results'].items() if '_B3_' in k}
          for t,d in data['exams'].items()}
    train=[g['net'] for g in data['generations']]
    assert len(train)==257
    content=json.dumps(dict(train=train,matched=matched,exam=exam),separators=(',',':'))
    (path/'pilot4.html').write_text(TEMPLATE.replace('__DATA__',content),encoding='utf8')


if __name__=='__main__':
    build(Path(__file__).parent/'runs'/'pilot4_g240_r0')
