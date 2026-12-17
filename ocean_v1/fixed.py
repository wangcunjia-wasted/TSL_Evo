"""Secondary diagnostic: keep drivers in place but preserve complex signals."""
import hashlib
import json
from pathlib import Path
import numpy as np
from ocean import Drive, N, SUB, HZ, make_drive, audio_envelopes
from simulate import simulate, peak


def freeze(d):
    # Original four corner weights are nonnegative with L2 norm 1.
    # Recover the common complex signal and the very first footprint.
    z = d.force
    magnitude = np.linalg.norm(z, axis=2)
    coherent = z.sum(axis=2)
    unit = np.divide(coherent, np.abs(coherent), where=(coherent!=0),
                     out=np.zeros_like(coherent))
    first = np.linalg.norm(z[0], axis=-1)
    total = np.linalg.norm(first, axis=-1, keepdims=True)
    if (total==0).any():
        raise ValueError("undefined first footprint for a silent source")
    weights = first/total
    force = (unit*magnitude)[:,:,None,:]*weights[None,:,:,None]
    ix = np.broadcast_to(d.indices[0], d.indices.shape)
    h = hashlib.sha256(ix.tobytes())
    h.update(force.tobytes())
    return Drive(ix,force,h.hexdigest())


def main(src, dest):
    dest.mkdir(exist_ok=False)
    base = json.loads((src/"physics.json").read_text())
    cfg = base["config"]
    frames, on = (cfg["on"]+cfg["tail"])*HZ, cfg["on"]*HZ
    env, hashes = audio_envelopes(on)
    if hashes!=base["source_sha256"]:
        raise ValueError("sources changed")
    rows = {}
    for seed in cfg["seeds"]:
        for family, inputs in (("synth",None),("field",env)):
            orig = make_drive(seed,frames,on,inputs)
            key = f"{family}_{seed}"
            if orig.digest!=base["rows"][key+"_linear"]["drive"]:
                raise ValueError("initial drive not reproduced")
            fixed = freeze(orig)
            del orig
            for nonlinear, mode in ((True,"mix"),(False,"linear")):
                tag = key+"_"+mode
                maps, energy, r = simulate(fixed, nonlinear, frames, on)
                np.savez_compressed(dest/(tag+".npz"), maps=maps, energy=energy)
                rows[tag] = r
                print(tag,flush=True)
            del fixed
    data = dict(config=cfg, fixed=True,source_sha256=hashes, rows=rows, peak_mib=peak(),
                sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                        [Path(__file__),*dest.glob("*.npz")]})
    (dest/"physics.json").write_text(json.dumps(data,indent=2),encoding="utf-8")


if __name__=="__main__":
    import argparse
    import os
    import ctypes
    parser = argparse.ArgumentParser()
    parser.add_argument("src",type=Path)
    parser.add_argument("dest",type=Path)
    args = parser.parse_args()
    if os.name=="nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
    main(args.src,args.dest)

