"""Low priority serial launcher. Pass a timezone-aware cutoff to every invocation."""
import argparse
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time
import threading

HERE=Path(__file__).resolve().parent
BJ=timezone(timedelta(hours=8))


def check():
    if time.time() >= deadline-90:
        raise SystemExit('Stopping before cutoff; resume with a new authorized deadline.')


def pause(seconds):
    check()
    time.sleep(seconds)
    check()


def watchdog():
    while time.time()<deadline-15:
        time.sleep(min(5,max(.05,deadline-15-time.time())))
    os._exit(124)


def worker(stage,rep):
    check()
    threading.Thread(target=watchdog,daemon=True).start()
    import pilot4 as p
    import p4_diagnostics as diag
    import p4_controls as ctrl
    import p4_lineage as lineage
    def single(*args,**kwargs):
        return ThreadPoolExecutor(max_workers=1)
    p.ThreadPoolExecutor=diag.ThreadPoolExecutor=ctrl.ThreadPoolExecutor=single
    if stage=='p4':
        folder=HERE/'runs'/f'pilot4_g240_r{rep}'
        step=p.step
        def throttled(*args,**kwargs):
            check()
            r=step(*args,**kwargs)
            pause(.11 if args[2]<=40 else .16)
            return r
        p.step=throttled
        p.run(folder,rep,240,resume=(folder/'config.json').exists())
        check()
        diag.assess(folder)
        check()
        ctrl.main(folder)
        lineage.trace(folder)
    elif stage=='p5':
        import pilot5
        pilot5.run(rep, pause)
    print('complete',stage,rep,datetime.now(BJ),flush=True)


def launch(stage,rep,cutoff):
    check()
    flags=(subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW) if os.name=='nt' else 0
    args=[sys.executable,'-B','-u',str(Path(__file__).resolve()),stage,'--until',cutoff,
          '--worker','--reps',str(rep)]
    log=HERE/'runs'/f'coast_{stage}_{rep}.log'
    with log.open('a',encoding='utf8') as stream:
        print('start',datetime.now(BJ),'cutoff',cutoff,file=stream,flush=True)
        proc=subprocess.Popen(args,cwd=HERE,stdout=stream,stderr=subprocess.STDOUT,creationflags=flags)
        print('running',stage,rep,'pid',proc.pid,log,flush=True)
        while proc.poll() is None:
            if time.time()>=deadline-10:
                proc.terminate()
                proc.wait()
                raise SystemExit(124)
            time.sleep(1)
        if proc.returncode:
            raise SystemExit(proc.returncode)
    print('complete',stage,rep,datetime.now(BJ),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['p4','p5'])
    parser.add_argument('--until',required=True)
    parser.add_argument('--reps',type=int,nargs='+',required=True,choices=[0,1,2])
    parser.add_argument('--worker',action='store_true')
    a=parser.parse_args()
    dt=datetime.fromisoformat(a.until)
    if dt.tzinfo is None:
        parser.error('use an explicit UTC offset')
    deadline=dt.timestamp()
    if a.worker:
        worker(a.stage,a.reps[0])
    else:
        for rep in a.reps:
            launch(a.stage,rep,a.until)
