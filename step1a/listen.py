"""Package one verified Dev round as a self-contained listening and ledger card."""
import base64
import io
import json
import wave
import numpy as np
from world import HERE, EXAMS, SR, FRAMES, HOP, WARM, END, render, scene, hear, calibration
from audit import DEV, digest


def build(folder):
    dev=folder/'dev'
    lock=json.loads((folder/'lock.json').read_text())
    for f,sha in lock['files'].items():
        if digest(dev/f)!=sha:
            raise ValueError(f)
    traces=json.loads((dev/'traces.json').read_text())
    s=scene(DEV,0,0)
    assert s.identities==(1,0,2)
    gain,history=calibration(DEV,0)
    with np.load(dev/'data.npz') as data:
        samples=data['samples'][0,0]
    cards=[]
    names={'one_bit':'只认有无','full':'早晚记忆','reflex':'纯反射'}
    total=FRAMES*HOP
    for i,exam in enumerate(EXAMS):
        cue=s.identities[i]
        wave_data=render(s,cue)
        np.testing.assert_array_equal(hear(wave_data,gain,history)[s.onset+4],samples[cue,0])
        stream=io.BytesIO()
        with wave.open(stream,'wb') as audio:
            audio.setparams((1,2,SR,0,'NONE','not compressed'))
            audio.writeframes(np.rint(np.clip(wave_data,-1,1)*32767).astype('<i2').tobytes())
        audio64=base64.b64encode(stream.getvalue()).decode()
        title=['原有线索 · 晚提示','只打乱早晚 · 早提示','完全独立 · 空提示'][i]
        rows=[]
        for key,label in names.items():
            r=next(r for r in traces if r['round']==0 and r['exam']==exam and r['policy']==key)
            assert (r['cue'],r['release_sample'])==(cue,s.release)
            bands=''
            for n,event,_ in r['events']:
                if event=='open':
                    bands+=f'<i class="delay" style="left:{100*n/total}%;width:{100*WARM/total}%"></i>'
                    bands+=f'<i class="ready" style="left:{100*(n+WARM)/total}%;width:{100*(END-WARM)/total}%"></i>'
            hit=any(t[1]=='hit' for t in r['events'])
            energy=r['events'][-1][2]-20
            openings='、'.join(f'{n/SR:.2f}s' for n,ev,_ in r['events'] if ev=='open') or '未触发'
            rows.append(f'<div class="line"><b>{label}</b><div class="track">{bands}<i class="release"></i><i class="cursor"></i></div><strong>{energy:+.1f}</strong></div><small>{openings} · {"接到" if hit else "错过"}</small>')
        cards.append(f'<article><h2>0{i+1}　{title}</h2><audio controls preload="metadata" src="data:audio/wav;base64,{audio64}"></audio>{"".join(rows)}</article>')
    html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TSL Evo · 同一轮，三种提示</title>
<style>
*{box-sizing:border-box}body{max-width:780px;margin:auto;background:#f6f6ef;color:#153936;font:16px/1.6 system-ui;padding:24px}
h1,h2{margin:5px 0}h1{font-size:26px}h2{font-size:17px}header{font-size:12px;letter-spacing:2px;color:#367064}
article{background:white;border:1px solid #d2ddd6;border-radius:14px;padding:16px 20px;margin:18px 0}
audio{width:100%;height:36px;margin:9px 0}p{font-size:14px}small{display:block;color:#55706a;margin:0 0 6px 86px}
.line{display:grid;align-items:center;grid-template-columns:86px 1fr 50px;font-size:14px}
.track{height:15px;position:relative;background:#eef2ee}i{height:100%;position:absolute}
.delay{background:#e2ba67}.ready{background:#11836f}.release{width:2px;background:#bf4427;left:RELEASE}
.cursor{width:1px;background:#172838;left:0}strong{text-align:right;font-variant-numeric:tabular-nums}
</style><header>TSL EVO　/　STEP 1A　·　DEV 01</header>
<h1>同一轮，三种提示</h1><p>三段各 6.4 秒，共用同一段背景。1.52 秒时提示音不同，5.50125 秒时同一份资源到达。听听哪一段让只认有无的策略多花了一次开阀费。</p>
<p>金色为预热，绿色为接取窗口，红线为释放。右侧是本轮净收益，已扣基础代谢。下方为实际触发时刻。播放游标仅用于试听，结算按采样点进行。</p>
CARDS
<script>
const all=document.querySelectorAll('audio');
for(const a of all){
 a.addEventListener('play',()=>{for(const b of all)if(b!==a)b.pause()});
 const sync=()=>{for(const c of a.parentNode.querySelectorAll('.cursor')) c.style.left=(a.currentTime/6.4*100)+'%'};
 a.addEventListener('timeupdate',sync);a.addEventListener('seeked',sync)
}
</script></html>"""
    html=html.replace('RELEASE',str(100*s.release/total)+'%').replace('CARDS',''.join(cards))
    (HERE/'LISTEN.html').write_text(html,encoding='utf8')


if __name__=='__main__':
    build(HERE/'runs/v2')
