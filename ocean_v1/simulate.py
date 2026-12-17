"""Run the paired M0 physics experiment, keeping bounded observation maps."""
import hashlib
import json
import os
import time
from pathlib import Path
from collections import deque
import numpy as np
import ctypes
from ocean import (N, BANDS, HZ, HORIZON, SUB, LOSS, ANGLE, STRENGTH, ROOT,
                   SOURCES, Ocean, make_drive, audio_envelopes)

SEEDS = (10501, 10502, 10503)
ON, TAIL = 24, 4
DT = HORIZON/HZ


def persistence(x, y):
    """Skill diagnostic for a 5-frame hold of band amplitudes, in [0,1]."""
    return 2*np.sum(x*y, axis=-1) / (np.sum(x*x+y*y, axis=-1) + 1e-20)


def simulate(drive, nonlinear, frames, forced):
    world = Ocean(nonlinear)
    hist = deque(maxlen=2*HZ+1)
    maps, energy, sync, ref = [], [], [], []
    score = []
    t0 = time.perf_counter()
    for t in range(frames):
        field = world.advance(drive)
        amp = np.sqrt(field)
        hist.append(amp)
        energy.append(world.energy)
        if t >= forced-1:
            expected = energy[forced-1] * (1-LOSS)**((t-forced+1)*SUB)
            if abs(expected - world.energy) > 1e-9*max(1., expected):
                raise ArithmeticError("withdrawal tail mismatch")
        if t >= 2*HZ and t < forced:
            # Spatial first moment across complex envelopes; plane wave at k=0 -> 1.
            sync.append(float(np.linalg.norm(world.z.sum(axis=0))**2 /
                              max(1e-20, world.energy*N*N)))
            ref.append([persistence(hist[-1-HORIZON], amp).mean(),
                        persistence(hist[0], amp).mean()])
        if t >= HORIZON:
            score.append(persistence(hist[-1-HORIZON], amp))
            if len(score) == HORIZON:
                maps.append([field.sum(-1), np.mean(score, axis=0)])
                score.clear()
    elapsed = time.perf_counter() - t0
    ref = np.mean(ref, axis=0)
    result = dict(nonlinear=nonlinear, drive=drive.digest, wall_s=elapsed,
                  realtime_factor=(frames/HZ)/elapsed, work=world.work,
                  dissipation=world.dissipated, final=world.energy,
                  residual=world.energy+world.dissipated-world.work,
                  max_step_error=world.max_residual, mean_coherence=float(np.mean(sync)),
                  hold_200ms=ref[0], hold_2s=ref[1], peak_working_set_mib=peak())
    return np.asarray(maps, dtype=np.float32), np.array(energy), result


def peak():
    if os.name != "nt":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                    ("peak", ctypes.c_size_t), ("rest", ctypes.c_size_t * 7)]
    info = Counters()
    info.cb = ctypes.sizeof(info)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(info), info.cb):
        raise ctypes.WinError()
    return info.peak/2**20


def main(dest):
    dest.mkdir(exist_ok=False)
    cfg = dict(size=N, bands=BANDS, steps=SUB, frame_hz=HZ, sources=SOURCES,
               loss=LOSS, strength=STRENGTH, angle=ANGLE, on=ON, tail=TAIL, dt=DT,
               seeds=SEEDS, first_map_s=2*DT)
    env, hashes = audio_envelopes(ON*HZ)
    rows = {}
    start = time.perf_counter()
    for seed in SEEDS:
        for family, amp in (("synth", None), ("field", env)):
            drive = make_drive(seed, (ON+TAIL)*HZ, ON*HZ, amp)
            for nonlinear in ((False, True) if seed % 2 else (True, False)):
                key = f"{family}_{seed}_{'mix' if nonlinear else 'linear'}"
                maps, energy, r = simulate(drive, nonlinear, (ON+TAIL)*HZ, ON*HZ)
                np.savez_compressed(dest/(key+".npz"), maps=maps, energy=energy)
                rows[key] = r
                print(key, round(r["wall_s"],2), "s", np.round(np.quantile(
                    maps[10:110,1], [.1,.5,.9]), 3), flush=True)
            del drive
    data = dict(config=cfg, source_sha256=hashes, rows=rows, peak_mib=peak(),
                wall_s=time.perf_counter()-start,
                sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in [ROOT/"ocean.py", ROOT/"simulate.py", *dest.glob("*.npz")]})
    (dest/"physics.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if os.name == "nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    main(args.dest)
