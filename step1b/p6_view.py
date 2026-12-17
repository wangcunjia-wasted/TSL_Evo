"""Offline variant explorer and descriptive (post hoc) cost sensitivity."""
from p6_audit import np, ROOT, ARMS, UNIT, read, get, table, json, SCALES


def extract():
    dots=[]
    rows=[]
    arms=[]
    for age in (40,80,160,256):
        pieces=[]
        for rep in range(3):
            with np.load(ROOT/f'r{rep}_g{age}.npz') as file:
                d=dict(file)
            p=get(d,'parent')
            for ai,a in enumerate(ARMS):
                z=get(d,'s_'+a)
                ids=z['idx']
                seat=ids//96
                dl=(z['late']-p['late'][seat]).sum(1)
                do=(z['opens']-p['opens'][seat]).sum(1)
                de=(z['early']-p['early'][seat]).sum(1)
                dp=(z['pay']-p['pay'][seat]).sum(2)
                fp=z['false_rounds'].sum(1)/(d['y']==2).sum()
                pieces.append(np.column_stack([np.full(768,rep),dl,do,de,fp,dp,
                                               z['pay'][:,2].sum(1)/(400*UNIT),
                                               (z['death'][:,2]<0).sum(1)]))
                for j in np.flatnonzero(dl>0):
                    dots.append([age,rep,ai,int(j),int(do[j]),int(dl[j]),int(de[j]),
                                 round(float(fp[j])*100,1),*[round(float(v)/(400*UNIT),6) for v in dp[j]],
                                 *[int(v>0) for v in dp[j]]])
                for k in range(3):
                    m=SCALES[ids%96]==SCALES[k*32]
                    assert m.sum()==256
                    arms.append(dict(g=age,rep=rep,arm=a,scale=round(float(SCALES[k*32]),1),n=int(m.sum()),
                        positive_late=int((m&(dl>0)).sum()),late5=int((m&(dl>=5)).sum()),
                        candidates=int((m&(dl>=5)&(do<=100)).sum()),
                        zero=int((m&(z['different_open'].sum(1)==0)).sum()),
                        changed_frame_fraction=float(z['different_open'][m].mean()/16000),
                        before_early=int(p['early'][seat[m]].sum()),lost_early=int(z['lost_early'][m].sum())))
        v=np.vstack(pieces)
        hi=v[:,1]>=5
        for cost,j in zip([2.,1.1,.55],[5,6,7]):
            win=v[hi&(v[:,j]>0)]
            rows.append(dict(g=age,cost=cost,n=len(v),late5=int(hi.sum()),min_extra=int(v[hi,2].min()),
                    median_extra=float(np.median(v[hi,2])),best_under_cap=int(v[v[:,2]<=100,1].max()),
                    within_cap_and_2_more=int(((v[:,2]<=100)&(v[:,1]>=2)).sum()),
                    within_cap_and_2_more_wins=int(((v[:,2]<=100)&(v[:,1]>=2)&(v[:,j]>0)).sum()),
                    late5_wins=len(win),origin_counts=np.bincount(win[:,0].astype(int),minlength=3).tolist(),
                    late5_wins_extra_median=float(np.median(win[:,2])) if len(win) else None,
                    late5_wins_false_median=float(np.median(win[:,4])) if len(win) else None,
                    late5_wins_profitable_at_low_price=int((win[:,8]>0).sum()),
                    late5_wins_alive_3_at_low_price=int((win[:,9]>=3).sum())))
    table('explore.csv',rows)
    table('by_scale.csv',arms)
    return dots


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>海岸变体 · 晚食与开阀</title>
<style>
*{box-sizing:border-box}body{background:#f3f5f1;color:#14323b;font:15px/1.65 "Microsoft YaHei",sans-serif;margin:0}
main{margin:28px auto;padding:0 14px;max-width:1080px}header{color:#156755;font-weight:700;letter-spacing:2px}
h1{font-size:clamp(24px,4vw,38px);line-height:1.35;margin:8px 0}p{margin:8px 0}
section{background:white;border-radius:14px;border:1px solid #dce4df;padding:16px;margin:16px 0}
nav{display:flex;gap:10px;flex-wrap:wrap}select{font:inherit;border:1px solid #bbc9c7;border-radius:6px;background:white;padding:5px;color:inherit}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:8px;margin:14px 0}
.cards div{background:#f1f6f4;border-radius:6px;font-size:13px;padding:9px 14px}.cards strong{font-size:24px;display:block;font-variant-numeric:tabular-nums}
canvas{display:block;width:100%;height:430px}small{font-size:13px;color:#43636b}.hover{min-height:50px;padding:10px;background:#eff4f7;border-radius:6px}
table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}td,th{text-align:right;padding:5px 10px;border-bottom:1px solid #dce4df}th:first-child,td:first-child{text-align:left}
</style>
<main><header>TSL EVO　/　PILOT 6　/　STEP A</header>
<h1>多捕获晚食，要多开多少次阀？</h1>
<p>每个点代表一个比同席亲代多命中晚食的变体。每个变体听四条生命，共 400 轮。切换成本只改变评分，动作和命中位置保持不变。</p>
<section>
<nav><label>代数 <select id="age"><option>256</option><option>160</option><option>80</option><option>40</option><option value="-1">全部</option></select></label>
<label>父群 <select id="rep"><option value="-1">全部</option><option>0</option><option>1</option><option>2</option></select></label>
<label>算子 <select id="arm"><option value="-1">全部</option><option value="0">M0 全参</option><option value="1">M0_half 半尺度</option><option value="2">M1a 输入</option><option value="3">M1b 循环</option><option value="4">M1c 动作头</option><option value="5">M2 基因复制</option></select></label>
<label>开阀成本 <select id="cost"><option value="0">2.00</option><option value="1">1.10</option><option value="2">0.55</option></select></label></nav>
<div class="cards" id="cards"></div>
<p><b style="color:#057353">绿色区域</b>为初筛要求，晚食至少多 5 次，开阀最多多 100 次。<b style="color:#b34d14">橙点</b>胜过亲代，<b style="color:#34688a">蓝点</b>未胜。两轴用非等距刻度放大小数值，重合点可能相互遮挡。</p>
<canvas id="plot" aria-label="横轴额外开阀，纵轴新增晚食，绿色区域为预注册初筛范围"></canvas>
<div id="hover" class="hover"></div>
</section>
<section><div style="overflow:auto"><table><thead><tr><th>算子</th><th>全部变体</th><th>晚食多 ≥5</th><th>其中胜亲代</th><th>其中最少额外开阀</th><th>入围</th></tr></thead><tbody id="rows"></tbody></table></div>
<p><small>胜亲代按同一批七名对手、固定百轮的反事实净收益判定，不代表活到最后。六个算子共享声景和扰动坐标。各代居民会因迁入发生更替，不能视为同一祖先的纵向追踪。</small></p></section></main>
<script>
const data=__DATA__,labels=['M0','M0_half','M1a','M1b','M1c','M2'],el=id=>document.getElementById(id),c=el('plot'),ctx=c.getContext('2d');
let points=[],cost=0;
const note='悬停或点按散点，查看该变体的亲代席位、早食变化和空轮误开。';
function render(){
const g=+el('age').value,r=+el('rep').value,a=+el('arm').value;cost=+el('cost').value;
const slice=data.filter(p=>(g<0||g===p[0])&&(r<0||r===p[1])&&(a<0||a===p[2]));
const sizes=768*(g<0?4:1)*(r<0?3:1),late=slice.filter(p=>p[5]>=5),keep=p=>p[4]<=100,win=p=>p[11+cost];
el('cards').innerHTML=[['全部变体',sizes*(a<0?6:1)],['晚食有增加',slice.length],['晚食增加 ≥5',late.length],['符合初筛',late.filter(keep).length]].map(([k,n])=>'<div>'+k+'<strong>'+n.toLocaleString()+'</strong></div>').join('');
el('rows').innerHTML=labels.map((l,i)=>{if(a>=0&&i!==a)return '';let z=late.filter(p=>p[2]===i);return '<tr>'+[l,sizes,z.length,z.filter(win).length,z.length?Math.min(...z.map(p=>p[4])):'—',z.filter(keep).length].map(v=>'<td>'+v+'</td>').join('')+'</tr>'}).join('');
const ratio=window.devicePixelRatio||1,W=c.clientWidth,H=c.clientHeight;c.width=W*ratio;c.height=H*ratio;ctx.scale(ratio,ratio);
const left=46,right=W-19,bottom=H-52,top=35,minX=Math.min(-15,...data.map(p=>p[4])),maxX=Math.max(4400,...data.map(p=>p[4]));
const f=x=>Math.asinh(x/30),X=x=>left+(right-left)*(f(x)-f(minX))/(f(maxX)-f(minX)),Y=y=>bottom-(bottom-top)*Math.log(y)/Math.log(110);
ctx.fillStyle='#d8f1df';ctx.fillRect(left,top,X(100)-left,Y(5)-top);
ctx.font='12px sans-serif';ctx.fillStyle='#34555d';ctx.textAlign='left';ctx.fillText('多命中晚食（次）',left,18);
function line(x,y,u,v,highlight){ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.strokeStyle=highlight?'#178057':'#dbe5e5';ctx.stroke()}
ctx.textAlign='right';for(let y of [1,2,3,5,10,20,40,80,100]){line(left,Y(y),right,Y(y),y===5);ctx.fillText(y,left-6,Y(y)+4)}
ctx.textAlign='center';let last=-50;for(let x of [-100,-50,0,25,100,300,1000,4000]){if(x<minX||X(x)-last<30)continue;line(X(x),top,X(x),bottom,x===100);ctx.fillText(x,X(x),bottom+19);last=X(x)}
ctx.fillText('相对亲代额外开阀（次）',(left+right)/2,H-6);
points=[];for(let k of [0,1]){ctx.fillStyle=k?'#be5518dd':'#255c927a';for(let p of slice){if(win(p)!==k)continue;let x=X(p[4]),y=Y(p[5]);ctx.beginPath();ctx.arc(x,y,k?3:2.1,0,Math.PI*2);ctx.fill();points.push([x,y,p])}}
el('hover').textContent=note}
function inspect(e){let b=c.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top,near=110,best=null;
for(let [u,v,p] of points){let d=(u-x)**2+(v-y)**2;if(d<=near){near=d;best=p}}
let p=best;el('hover').textContent=p?('第 '+p[0]+' 代 · 父群 '+p[1]+' · '+labels[p[2]]+' · 第 '+(1+Math.floor(p[3]/96))+' 席 · 变体 '+(1+p[3]%96)+'　额外开阀 '+p[4]+'，晚命中 +'+p[5]+'，早命中变化 '+p[6]+'，空轮误开 '+p[7]+'%，每轮收益变化 '+p[8+cost].toFixed(4)):note}
c.onpointermove=c.onpointerdown=inspect;
for(let id of ['rep','age','arm','cost'])el(id).onchange=render;window.onresize=render;render()
</script></html>"""


if __name__=='__main__':
    dots=extract()
    (ROOT/'variants.html').write_text(PAGE.replace('__DATA__',json.dumps(dots,separators=(',',':'))),encoding='utf8')
