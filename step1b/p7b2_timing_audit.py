"""Read-only post-hoc timing histogram audit for Pilot 7B-2 g=256 champions.

Measures exact post-cue open latency (respecting READY=400ms cooldown) and opens/trial by outcome
to diagnose why high-recall 900Hz-selective Late lineages still lost energy at W3 (c=1.35) and W4 (c=2.00).
Does NOT modify any evolved genomes or touch sealed 610199.
"""
import json
from pathlib import Path
import numpy as np

from p6b_evolve import frozen, scores, load, atomic_text
from p7b2_world import ARMS, BIOMES, seed, render_biome_life
from p7b2_evolve import ROOT
from pilot4 import w, encode

BINS_MS = [(-400, 0), (0, 400), (400, 800), (800, 1200), (1200, 1600), (1600, 2000), (2000, 2800), (2800, 6000)]


def audit_seat(base, g_row: np.ndarray, rep: int, arm: str, z: int, n_lives: int = 8, rounds: int = 100):
    biome = BIOMES[arm][z]
    k = seed(rep, 9, z, 256)
    raws, evs = zip(*[render_biome_life(k, l, biome, "West", exam_mode="clued", rounds=rounds) for l in range(n_lives)])
    raw_arr = np.stack(raws)
    ev_arr = np.stack(evs)
    h = encode(base, raw_arr)
    req = (scores(g_row, h) > 0)[0].cpu().numpy()

    counts_by_y = {0: [], 1: [], 2: []}
    late_lags = []
    for l in range(n_lives):
        last = -w.READY
        offset = 0
        for n, y, rel, onset in ev_arr[l]:
            n, y, rel, onset = int(n), int(y), int(rel), int(onset)
            t_opens = []
            for f in np.flatnonzero(req[l, offset:offset + n]) + 1:
                t = (offset + int(f)) * w.HOP
                if t - last >= w.READY:
                    last = t
                    t_opens.append((int(f) - onset) * 40)
            counts_by_y[y].append(len(t_opens))
            if y == 1:
                late_lags.extend(t_opens)
            offset += n

    lags = np.asarray(late_lags, dtype=np.int64)
    n_late = max(1, len(counts_by_y[1]))
    hist = {
        f"{a/1000:.1f}-{b/1000:.1f}s": round(float(np.sum((lags >= a) & (lags < b)) / n_late), 4)
        for a, b in BINS_MS
    }
    return dict(
        delay_s=biome.late_s,
        n_late_trials=len(counts_by_y[1]),
        opens_per_late=round(float(np.mean(counts_by_y[1])), 3),
        opens_per_early=round(float(np.mean(counts_by_y[0])), 3),
        opens_per_empty=round(float(np.mean(counts_by_y[2])), 3),
        late_hist_per_trial=hist,
    )


def main():
    base, _ = frozen()
    out = {}
    for rep in (0, 1, 2):
        rdir = ROOT / f"r{rep}"
        ex256 = json.loads((rdir / "exam_256.json").read_text(encoding="utf-8"))
        pops, _ = load(rdir, 256)
        rep_res = {}
        for arm in ARMS:
            for suf, z in (("_W1", 1), ("_W2", 2), ("_W3", 3), ("_W4", 4), ("_W4_stop", 4)):
                k = arm + suf
                seats = ex256["zones"][k]["seats"]
                # Pick highest Late-recall seat (if any seat has >= 20% Late)
                best_l = max(seats, key=lambda s: (s["clued"]["late"], s["clued"]["net"]))
                if best_l["clued"]["late"] < 0.20:
                    continue
                idx = best_l["slot"] - 1
                res = audit_seat(base, pops[k].genes[idx:idx + 1], rep, arm, z, n_lives=8, rounds=100)
                res["slot"] = best_l["slot"]
                res["clued_late"] = best_l["clued"]["late"]
                res["clued_net"] = best_l["clued"]["net"]
                res["clued_false"] = best_l["clued"]["false_open"]
                res["p900_opens"] = best_l["pitch_900"]["opens"]
                res["p2200_opens"] = best_l["pitch_2200"]["opens"]
                rep_res[k] = res
                h = res["late_hist_per_trial"]
                print(
                    f"r{rep} {k:15} s#{res['slot']} (d={res['delay_s']:.2f}s) L={res['clued_late']*100:.1f}% net={res['clued_net']:+.3f} "
                    f"op/L={res['opens_per_late']:.2f} op/Em={res['opens_per_empty']:.2f} | "
                    f"[0-0.4]={h['0.0-0.4s']:.2f} [0.4-0.8]={h['0.4-0.8s']:.2f} [0.8-1.2]={h['0.8-1.2s']:.2f} "
                    f"[1.2-1.6]={h['1.2-1.6s']:.2f} [1.6-2.0]={h['1.6-2.0s']:.2f}",
                    flush=True,
                )
        out[str(rep)] = rep_res
    atomic_text(ROOT / "timing_audit.json", out)
    print("Saved ->", ROOT / "timing_audit.json", flush=True)


if __name__ == "__main__":
    main()
