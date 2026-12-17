"""Make an offline audition page. Preview audio is never an experiment input."""
import io, os, base64, json, html, math
from pathlib import Path
import numpy as np
import soundfile as sf
from library_ocean import catalog, ROOT, PACKS

def preview(r):
    n=min(16000*10,r['frames'])
    offset=max(0,min(r['frames']-n, int((r['loudest_s']-3)*16000)))
    a,sr=sf.read(ROOT/r['audio'],start=offset,frames=n)
    a*=min(.55/max(abs(a)),.077/np.sqrt(np.mean(a*a)))
    fade=np.linspace(0,1,640)
    a[:640]*=fade
    a[-640:]*=fade[::-1]
    f=io.BytesIO()
    sf.write(f,a,16000,subtype='PCM_16',format='WAV')
    return dict(offset=round(offset/16000,2),clip=base64.b64encode(f.getvalue()).decode(),
                peaks=[round(float(np.max(abs(c))),4) for c in np.array_split(a,88)])

def duration(sec):
    m,s=divmod(round(sec),60)
    return f'{m:02d}:{s:02d}'

def main():
    rows=list(catalog().values())
    groups={'continuous':'连续实录','structural':'结构声作品','event':'海洋事件','legacy':'原有环境'}
    summary=[]
    for key,grp in groups.items():
        items=[x for x in rows if x['kind']==key]
        summary.append((grp,len(items),sum(i['seconds'] for i in items)))
    print(summary)
    rows.sort(key=lambda r: (list(groups).index(r['kind']), -r['seconds']))
    parts=[]
    for r in rows:
        label=html.escape(r['label'])
        p=preview(r)
        bars=''.join(f'<i style="height:{max(2,round(100*x/max(p["peaks"])))}%"></i>' for x in p['peaks'])
        issue=[]
        if r['source_rate']<16000:issue.append('低带宽')
        if r['source_rate']>192000:issue.append('超声频段仅存原档')
        if r['near_clip_share']>.0001:issue.append('近满幅')

        licence=r['license'].split('creativecommons.org/')[-1].strip('/').replace('licenses/','CC ').replace('publicdomain/zero','CC0').replace('publicdomain/mark','PDM').upper()
        parts.append(f"""<article data-kind="{r['kind']}" data-id="{r['id']}">
        <div class="name"><em>{groups[r['kind']]}　{' · '.join(issue)}</em><h3>{label}</h3>
        <small>{r['id']}　·　{duration(r['seconds'])}　·　原始 {r['source_rate']/1000:g} kHz</small></div>
        <div class="player"><button aria-label="试听{label}" data-start="{p['offset']}" data-clip="{p['clip']}">▶</button>
        <div><div class="bars">{bars}</div><small>从 {duration(p['offset'])} 试听</small></div></div>
        <div class="credits"><a href="{r['audio']}">完整 WAV ↗</a>　<a target="_blank" rel="noopener" href="{html.escape(r['source'])}">来源 ↗</a>
        <small>{html.escape(str(r['credit']).split(' – bioacoustic')[0])}<br>{html.escape(licence)}</small></div>
        </article>""")
    buttons=''.join(f'<button data-key="{k}">{v}</button>' for k,v in groups.items())
    buf=(ROOT/'listen_template.html').read_text('utf8')
    buf=buf.replace('@ROWS@',''.join(parts)).replace('@BUTTONS@',buttons)
    buf=buf.replace('@N@',str(len(rows))).replace('@DUR@',duration(sum(r['seconds'] for r in rows))).replace('@PACKS@',json.dumps(PACKS))
    (ROOT/'SOUND_BANK.html').write_text(buf,'utf8')

if __name__=='__main__':main()
