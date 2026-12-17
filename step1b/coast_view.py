"""Offline, dependency-free comparison of development results."""
from coast_summary import RUN, ARMS, read, json

def bundle(data,variants):
    rows=[]
    for run,m in zip(data['p5'],variants):
        groups={}
        for a in ARMS:
            x=run['groups'][a]
            pts=[]
            for tag,z in [*x['checkpoints'].items(),('复核',x['confirm'])]:
                pool=z['pond']
                pts.append(dict(tag=tag,solo=z['solo_alive'],actual=pool['alive'],avg=z['means'],
                         net=pool['ghost_mean'],late=z['max_late'],seats=z['seats'],
                         byseat=pool['live_seats'],life=pool.get('alive_by_life')))
            groups[a]=dict(points=pts,mut=m[a],validated=x['validated'])
        rows.append(groups)
    return rows


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>海岸实验 · Pilot 5</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5ef;color:#152f38;font:15px/1.65 'Microsoft YaHei',sans-serif}
main{width:min(1100px,96%);margin:0 auto;padding:36px 8px}h1,h2,p{margin:0 0 12px}h1{font-size:clamp(25px,4vw,40px);line-height:1.3}h2{font-size:19px}
small,.note{color:#445f68;font-size:13px}.cap{font-weight:700;font-size:13px;letter-spacing:2px;color:#006f6a}
section{background:#fff;padding:20px;border:1px solid #d9e1dc;border-radius:14px;margin-top:16px}
nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:10px 0}button{background:#e1ebe6;color:#243f42;padding:8px 14px;border:0;border-radius:18px;font:inherit;cursor:pointer}
button[aria-pressed=true]{background:#103841;color:white}button:focus-visible{outline:3px solid #d36f38}
.flex{display:grid;grid-template-columns:1fr 1fr;gap:22px}.track{background:#eff2ef;position:relative;height:10px;border-radius:4px;margin:2px 0}.track i{border-radius:4px;display:block;height:100%}
.row{display:grid;grid-template-columns:50px 1fr 90px;gap:7px;align-items:center;padding:6px 0;font-variant-numeric:tabular-nums}
.row.active{background:#edf6f2}.row span:last-child{text-align:right}.blue{color:#126d85}.orange{color:#a74919}
.overflow{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:7px 9px;text-align:right;border-bottom:1px solid #ebefed}th{background:#f4f7f5}td:first-child,th:first-child{text-align:left}
b{font-weight:700}.result{font-size:17px;background:#e4f0eb;border-radius:10px;padding:14px 16px;margin-bottom:14px}
@media(max-width:760px){.flex{grid-template-columns:1fr}section{padding:12px}button{font-size:13px;padding:6px 9px}}
</style>
<main><p class="cap">TSL EVO　 /　PILOT 5　 /　开发声景</p>
<h1>分食压力能让早食者学会晚食吗？</h1>
<p>每次重复由同一批八个个体分成三组。选择重复、环境和检查点，查看同一批个体分别独享和分食的表现。</p>
<nav id="rep" aria-label="演化重复"></nav><nav id="arm" aria-label="实验组"></nav>
<section><div id="overview" class="result"></div>
<div class="flex"><div><h2>活满百轮的席位 × 生命数</h2>
<p class="note">满格 64，<b class="blue">上条为单独考场</b>，<b class="orange">下条为原环境</b>。</p><div id="survival"></div></div>
<div><h2>独享时的食物召回率</h2>
<p class="note">满格 100%，<b class="blue">上条为八席平均早食</b>，<b class="orange">下条为八席平均晚食</b>。</p><div id="recall"></div></div></div>
<p class="note" id="context"></p></section>
<section><h2>同一检查点的八席表现</h2><nav id="point" aria-label="诊断检查点"></nav>
<p id="atpoint"></p><div class="overflow"><table><thead><tr><th>席位</th><th>单独角色</th><th>早召回</th><th>晚召回</th><th>空轮误开</th><th>正常收益</th><th>随机早晚</th><th>完全独立</th><th>单独存活</th><th>原环境存活</th></tr></thead><tbody id="detail"></tbody></table></div>
<p class="note">每席 8 条生命。每轮净收益与召回按完整 100 轮结算，存活按真实死亡退出结算。第 240 代和复核卷使用相同个体、不同声景。各代独立抽卷，跨代变化包含难度波动。</p></section>
<section><h2>变异后，晚食命中能否换来繁殖机会？</h2><div id="mut"></div>
<p class="note">事后分析，汇总 240 代所有子代。每个子代只与同席亲代比较，按四生共 400 轮计。独享上界按原动作将每次命中改成 10 点，亲代仍按当时分成计分。不同变体共享环境和祖先。</p></section>
<p class="note">演化重复是独立比较单位。八个席位受家系保护，无法据此判断自由繁殖下能否稳定共存。未使用封存卷。</p></main>
<script>
const data=__ROWS__,el=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%',num=x=>(x>0?'+':'')+x.toFixed(4);
let rep=0,arm=2,point=7;
const roles={early:'早食',late:'晚食',mixed:'混合',dual:'双延迟',silent:'静默',not_qualified:'未达标'};
function nav(id,items,active,select){let root=el(id);root.replaceChildren();items.forEach((x,i)=>{const b=document.createElement('button');b.textContent=x;b.setAttribute('aria-pressed',i===active);b.onclick=()=>{select(i);draw();el(id).children[i].focus()};root.append(b)})}
function graph(pts,vals,cap,fmt){return pts.map((p,i)=>{let v=vals(p);return '<div class="row '+(i===point?'active':'')+'"><span>'+p.tag+'</span><div>'+v.map((n,j)=>'<div class="track"><i style="background:'+(j?'#bc5d29':'#197894')+';width:'+100*n/cap+'%"></i></div>').join('')+'</div><span>'+v.map(fmt).join(' / ')+'</span></div>'}).join('')}
function draw(){
const a='C'+arm,x=data[rep][a],p=x.points[point],m=x.mut;
nav('rep',data.map((_,i)=>'重复 '+i),rep,i=>rep=i);nav('arm',['C0　独享','C1　固定对手','C2　共同演化'],arm,i=>arm=i);
nav('point',x.points.map(t=>t.tag==='复核'?t.tag:'第 '+t.tag+' 代'),point,i=>point=i);
el('overview').textContent='重复 '+rep+' · '+a+'　末代经复核和干预通过晚食门槛 '+x.validated.length+'/8 席。当前卷单独存活 '+p.solo+'/64，原环境存活 '+p.actual+'/64。';
el('survival').innerHTML=graph(x.points,t=>[t.solo,t.actual],64,n=>n);
el('recall').innerHTML=graph(x.points,t=>[t.avg.early,t.avg.late],1,n=>Math.round(n*100)+'%');
el('context').textContent=['C0 原环境就是独享，两个存活数应相同。','C1 八名目标各自面对固定的七个对手，统计的是八个独立池中的目标席位。','C2 八席同池，活体同刻分食。死亡后退出，剩余个体继续分食。'][arm];
el('atpoint').textContent='单独平均净收益 '+num(p.avg.net)+'，原环境平均净收益 '+num(p.net)+'。最高晚食召回 '+pct(p.late)+'。'+(arm===2?'八条生命末轮剩余席数依次为 '+p.life.join('、')+'。':'');
el('detail').innerHTML=p.seats.map((s,i)=>'<tr>'+[i+1,roles[s.role],pct(s.clued.early),pct(s.clued.late),pct(s.clued.false_open),num(s.clued.net),num(s.swap.net),num(s.indep.net),s.clued.survival+'/8',p.byseat[i]+'/8'].map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');
el('mut').innerHTML='<p>'+m.trials+' 个变体中，有 '+m.extra.n+' 个比亲代多命中晚食，其中 '+m.extra.wins+' 个收益超过亲代，'+m.extra.kept+' 个最终被保留。</p><p>多命中至少 10 次晚食的 '+m.extra_10.n+' 个变体中，即使独享仍无法超过原亲代的有 <b>'+m.extra_10.fail_even_alone+'</b> 个。</p>';
}draw()
</script></html>"""


if __name__=='__main__':
    rows=bundle(read(RUN/'pilot5_summary.json'),read(RUN/'pilot5_variants.json'))
    (RUN/'pilot5.html').write_text(PAGE.replace('__ROWS__',json.dumps(rows,allow_nan=False)),encoding='utf8')
