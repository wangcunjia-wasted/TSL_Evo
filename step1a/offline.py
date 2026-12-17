"""Offline local evaluation. Run with -I -S -B. No startup scripts or remote access."""
import sys
from pathlib import Path

if not sys.flags.isolated or not sys.flags.no_site or not sys.dont_write_bytecode:
    raise RuntimeError('Use python -I -S -B offline.py ...')


def deny_external(event, args):
    if event.startswith(('socket.', 'subprocess.', 'os.spawn', 'os.exec', 'os.startfile')) or event=='os.system':
        raise PermissionError(f'Offline experiment denies {event}')


sys.addaudithook(deny_external)
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.append(str(Path(sys.prefix)/'Lib/site-packages'))
import audit as a
import json

folder=HERE/'runs/v2'
out=folder/'sealed'
chunks=folder/'offline_parts'


def check():
    lock=json.loads((folder/'lock.json').read_text())
    a.require(a.signature()==lock['signature'],'sources changed')
    for f,sha in lock['files'].items():
        a.require(a.digest(folder/'dev'/f)==sha,'Dev data changed')
    return lock['signature']


def resume():
    sig=check()
    a.require(not any(out.iterdir()),'Sealed target already populated')
    reference=a.symbolic()
    chunks.mkdir(exist_ok=True)
    manifest=chunks/'identity.json'
    version=dict(lock=a.digest(folder/'lock.json'),seed=a.TEST,runner=a.digest(__file__))
    if manifest.exists():
        a.require(json.loads(manifest.read_text())==version,'wrong checkpoint version')
    else:
        a.write(manifest,version)
    for life in range(32):
        file=chunks/f'life{life:02d}.npz'
        mark=file.with_suffix('.json')
        if not mark.exists():
            traces=[]
            data=a.play_life(a.TEST,life,True,traces)
            a.np.savez_compressed(file,**data)
            a.write(mark,dict(life=life,sha=a.digest(file),traces=traces))
            print(f'{life+1}/32 completed locally',flush=True)
    rows=[]
    traces=[]
    for life in range(32):
        file=chunks/f'life{life:02d}.npz'
        record=json.loads(file.with_suffix('.json').read_text())
        a.require(record['life']==life and a.digest(file)==record['sha'],'corrupt checkpoint')
        with a.np.load(file,allow_pickle=False) as raw:
            rows.append(dict(raw))
        traces.extend(record['traces'])
    data={k:a.np.stack([row[k] for row in rows]) for k in rows[0]}
    stats=a.aggregate(data)
    stats.update(symbolic=reference,seed=a.TEST,signature=sig,runner=version)
    with a.np.load(folder/'dev/data.npz',allow_pickle=False) as train:
        stats['probes']=a.probes(train,data)
    stats['gates']=a.verdict(stats)
    stats['pass']=all(stats['gates'].values())
    check()
    a.np.savez_compressed(out/'data.npz',**data)
    a.write(out/'traces.json',traces)
    a.write(out/'results.json',stats)
    print(stats['gates'],stats['delayed'],flush=True)
    if stats['pass']:
        a.write(folder/'complete.json',dict(signature=sig,files={p.name:a.digest(p) for p in out.iterdir()}))
    else:
        raise SystemExit('Failed gate, see results.json')


if __name__=='__main__':
    if sys.argv[1:] == ['sealed']:
        resume()
    elif sys.argv[1:] == ['listen']:
        import listen
        check()
        listen.build(folder)
    elif sys.argv[1:] == ['check']:
        import socket
        try:
            s=socket.socket()
        except PermissionError:
            print('Offline guard active')
        else:
            s.close()
            raise ValueError('Network guard missing')
        check()
        print('Locked sources and Dev files intact')
    else:
        raise ValueError('Choose check, sealed or listen')
