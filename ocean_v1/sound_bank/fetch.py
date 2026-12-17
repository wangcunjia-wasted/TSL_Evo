"""Download the selected public recordings. Checksums before publication."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
import os, hashlib, json, requests, time

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'originals'
META=ROOT/'metadata'
def manifest():
    deny=''.join(p.read_text('utf-8-sig') for p in (ROOT.parents[1]/'real_tsl/data').glob('*manifest*.json')).casefold()
    records=[]
    def ia(code,title,item,idx=0,kind='continuous'):
        if item.casefold() in deny: raise ValueError('Historical item: '+item)
        m=json.loads((META/(item+'.json')).read_text('utf8'))
        f=m['files'][idx]
        assert m['identifier']==item and '-nd' not in m['licenseurl']
        records.append(dict(id=code,label=title,kind=kind,item=item,
            credit=m['creator'],license=m['licenseurl'],source='https://archive.org/details/'+item,
            original=f['name'],url='https://archive.org/download/'+item+'/'+quote(f['name']),
            bytes=int(f['size']),md5=f['md5'],sha1=f['sha1']))
    key='2019-Orcasound-examples/20190921_185526-191326_OrcasoundLab-KL-Nbound.ogg'
    records.append(dict(id='orca_lab',label='萨利希海 · Orcasound 水听器 K/L 过境记录',kind='continuous',item='Orcasound20190921',
        credit='Orcasound – bioacoustic data for marine conservation (accessed 2026-12-16)',
        license='https://creativecommons.org/licenses/by-nc-sa/4.0/',source='https://registry.opendata.aws/orcasound/',
        original=key,url='https://acoustic-sandbox.s3.amazonaws.com/'+key,bytes=16374174))
    ia('thunder_dry','少雨雷暴','250677CroonerStorm',2)
    ia('dawn_32','塞贝尼纳 · 黎明鸟群','sebenina_dawn_chorus',2)
    ia('jungle_night','危地马拉 · 金字塔顶雨林夜声','RainforestNight',2)
    ia('howlers','危地马拉 · 日落时的吼猴','160329025MiradorNature',2)
    ia('dawn_60','爱沙尼亚南部 · 一小时晨鸣','dawn-chorus-may-06-2022-st-full',1)
    ia('jungle_day','危地马拉 · 拉丹塔雨林','LaDantaNature',2)
    for id,title,idx in [('underwater','瑞典 · 水下石块与高频虫声',18),('bridge_current','瑞典 · 高桥水流',22),('ants','瑞典 · 蚂蚁、树根与脚步振动',6),('dam','瑞典 · 水坝城市侧',10)]:
        ia(id,title,'UnderwaterSounds-SollefteaSwedenExpedition-July2010',idx)
    ia('golden_gate','金门大桥 · 桥索声作品','SingingBridges',15,'structural')
    ia('brooklyn','布鲁克林大桥 · 桥索声作品','SingingBridges',12,'structural')
    for id,title,item in [
        ('calving','冰川崩解 · 标注 3×','a53jd33calving-3x'),
        ('blue','东北太平洋蓝鲸 · 标注 10×','nepblue24s10x'),
        ('tremor','海底谐波震颤 · 标注 16×','tremorx16-wav-recovered'),
        ('bloop','冰震 · Bloop','bloop'),('julia','冰山搁浅 · Julia','julia-sound'),
        ('upsweep','海底上扫声 · Upsweep 标注 20×','upsweep20x'),
        ('quake','地震水声 · Pioneer 阵列','pio-eq-244-1159'),
        ('modem','挑战者深渊 · 船只调制解调器信号','challengerdeep-25june2020-011003-shipglorius-modem-x10-2'),
        ('hz52','52 Hz 声音 · 标注 10×','ak52-10x'),
        ('humpback','阿拉斯加座头鲸','akhumphi1x'),('fish','美属萨摩亚雀鲷','damselfish-clip-american-samoa-hydrophone'),
        ('ship','美属萨摩亚 · 船舶宽带噪声','hb-ship-amsnp')]:
        ia(id,title,'noaa-pmel-acoustics-'+item,0,'event')
    return records

def path(r):
    return RAW/(r['id']+Path(r['original']).suffix.lower())

def digest(file,alg='sha256'):
    h=hashlib.new(alg)
    with file.open('rb') as f:
        for block in iter(lambda:f.read(512*1024),b''): h.update(block)
    return h.hexdigest()

def verify(file,r):
    if file.stat().st_size!=r['bytes']:raise ValueError('unexpected size '+str(file.stat().st_size))
    for key in ('md5','sha1','sha256'):
        if r.get(key) and digest(file,key)!=r[key]:raise ValueError('checksum '+key)

def fetch(r):
    f=path(r)
    if f.exists():
        verify(f,r)
        return
    tmp=f.with_suffix(f.suffix+'.part')
    for attempt in range(3):
        try:
            with requests.get(r['url'],stream=True,timeout=(12,30)) as res:
                res.raise_for_status()
                with tmp.open('wb') as out:
                    for block in res.iter_content(128*1024):
                        out.write(block)
                        if out.tell()>r['bytes']:raise ValueError('oversized')
                verify(tmp,r)
                etag=res.headers.get('ETag','').strip('"')
                if 'md5' not in r and len(etag)==32 and digest(tmp,'md5')!=etag:
                    raise ValueError('ETag mismatch')
            tmp.replace(f)
            print('OK',f.name,f.stat().st_size,flush=True)
            return
        except Exception as e:
            print('retry',attempt,f.name,str(e)[:135],flush=True)
            tmp.unlink(missing_ok=True)
            time.sleep(attempt+1)
    print('FAILED',f.name,flush=True)

if __name__=='__main__':
    RAW.mkdir(exist_ok=True)
    jobs=manifest()
    lock=ROOT/'bank.json'
    if lock.exists():
        expected={a['id']:a['original_sha256'] for a in json.loads(lock.read_text('utf8'))['records'] if 'original_sha256' in a}
        for r in jobs:
            if r['id'] in expected:r['sha256']=expected[r['id']]
    with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,jobs))
    if not all(path(r).exists() for r in jobs): raise SystemExit(1)
