"""Pilot 7B-2 Mini-Probe: Single-variable test of the Delay Stepping-Stone Hypothesis on West Coast.

Compares TWO strictly matched 5-region arms on West (6% Early / 24% Late / 70% Empty),
using exact same costs (0.18, 0.45, 0.85, 1.35, 2.00), windows (480, 420, 370, 330, 300ms),
biomass (64, 36, 36, 36, 36), Chrono-GRU8 init, and IDENTICAL W4 target (1.04s/1.84s, 300ms, c=2.00):
  - FlatDelay:   Late stays 1.84s across W0..W4 (only fixes B0 Primordial Soup c=0.18 + 5 cost steps)
  - DelayBridge: Late stretches smoothly 1.04 -> 1.24 -> 1.44 -> 1.64 -> 1.84s (>=110ms overlap per hop!)

Strictly dev-only (seed root 490000000), never touches sealed 610199 or any existing run folder.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import time
from pathlib import Path
import numpy as np

from pilot2 import Biome
from pilot4 import w, Sound, encode, torch, scores, birth, Population, evaluate
from p6_physics import trace, replay, UNIT
from p6b_evolve import chrono, make_pool, sweep, finish, frozen
from p7b_world import weather, labels, PRIOR
from p6b_exams import score_row, checks
from pilot5 import label_trial

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "pilot7b_delay_probe"
SEED_ROOT = 490000000

RES = (64, 36, 36, 36, 36)
COSTS = (0.20, 0.45, 0.85, 1.35, 2.00)
WINDOWS = ((200, 680), (210, 630), (220, 590), (230, 560), (240, 540))

ARMS = {
    "FlatDelay": tuple(
        Biome(f"Flat_W{z}", 1.04, 1.84, w0, w1, c)
        for z, ((w0, w1), c) in enumerate(zip(WINDOWS, COSTS))
    ),
    "DelayBridge": tuple(
        Biome(f"Bridge_W{z}", 1.04, ld, w0, w1, c)
        for z, (ld, (w0, w1), c) in enumerate(zip((1.04, 1.24, 1.44, 1.64, 1.84), WINDOWS, COSTS))
    ),
}


def s_key(kind, z, g, a=0):
    return SEED_ROOT + kind * 100000 + z * 10000 + g * 10 + a


def render_life(key, l, biome: Biome, prior_key: str, exam_idx: int = 0, rounds: int = 100):
    gain, hist = w.calibration(key, l)
    raw = np.empty((rounds * 160, 34), np.float32)
    outcomes = np.empty(rounds, np.int64)
    releases = np.empty(rounds, np.int64)
    onsets = np.empty(rounds, np.int64)
    for j in range(rounds):
        onset, shifts, bg, shift, phase = weather(key, l, j)
        ids = labels(key, l, j, prior_key)
        y = ids[0]
        cue = ids[exam_idx]
        if y == 2:
            rel = None
        else:
            d = biome.early_s if y == 0 else biome.late_s
            rel = onset * w.HOP + int(round(w.SR * d)) + int(shifts[y])
        wave = bg.copy()
        wave[onset * w.HOP:(onset + 6) * w.HOP] += w.tone((400, 900, 2200)[cue] * (1 + shift), phase, 6 * w.HOP, 0.115)
        if rel is not None:
            wave[rel:rel + 3 * w.HOP] += w.tone(4800 * (1 + shift), phase, 3 * w.HOP, 0.12)
        raw[j * 160:(j + 1) * 160] = w.hear(wave, gain, hist)
        hist = bg[-2 * w.HOP:].copy()
        outcomes[j] = y
        releases[j] = rel if rel is not None else -1
        onsets[j] = onset
    return raw, outcomes, releases, onsets


@torch.inference_mode()
def make_sound(base, pool, key, biome: Biome, prior_key: str, n_lives: int = 4, exam_idx: int = 0):
    jobs = [pool.submit(render_life, key, l, biome, prior_key, exam_idx, 100) for l in range(n_lives)]
    raws, ys, rels, ons = zip(*(j.result() for j in jobs))
    h = encode(base, np.stack(raws))
    return Sound(h, np.stack(ys), np.stack(rels), np.stack(ons), biome)


def make_plan(z, g, a):
    rng = np.random.default_rng(s_key(3, z, g, a))
    delta = rng.standard_normal((26, 1089)).astype(np.float32)
    sd = np.full(1089, 0.035, np.float32)
    sd[208] = 0.04
    sd[209:273] = 0.08
    delta *= sd
    delta *= np.array([0.3, 1.0, 2.5] * 8 + [0.3, 0.3], np.float32)[:, None]
    return (
        delta,
        np.random.default_rng(s_key(4, z, g, a)).permutation(8),
        np.random.default_rng(s_key(5, z, g, a)).permutation(56),
        np.random.default_rng(s_key(6, z, g, a)).permutation(8)[:2],
        np.random.default_rng(s_key(7, z, g, a)).permutation(8),
    )


def eval_3exam(base, pool, genes, prior_key: str, key: int):
    target_biome = ARMS["DelayBridge"][4]  # exact original W4/B3 coast (1.04/1.84s, 300ms, c=2.0)
    ex_sounds = [make_sound(base, pool, key, target_biome, prior_key, n_lives=8, exam_idx=i) for i in range(3)]
    y = ex_sounds[0].outcomes
    seats = [dict() for _ in range(8)]
    for s, ename in zip(ex_sounds, w.EXAMS):
        rows = evaluate(genes, s)
        for i, row in enumerate(rows):
            seats[i][ename] = score_row(row, y)
    out = []
    for i, m in enumerate(seats):
        role, paired = label_trial(m, y)
        checks(m, y.shape[1])
        c = m["clued"]
        out.append(dict(
            slot=i + 1,
            role=role,
            net=round(c["net"], 4),
            survival=int(c["survival"]),
            early=round(c["early"], 4),
            late=round(c["late"], 4),
            false_open=round(c["false_open"], 4),
            opens=round(c["opens"], 2),
            swap_net=round(m["swap"]["net"], 4),
            swap_late=round(m["swap"]["late"], 4),
            late_drop=round(c["late"] - m["swap"]["late"], 4),
            indep_net=round(m["indep"]["net"], 4),
            vs_swap_gap=round(m["vs_swap"]["gap"], 4),
            vs_swap_wins=int(m["vs_swap"]["wins"]),
        ))
    return out


@torch.inference_mode()
def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    base, _ = frozen()
    fork, finish_g = 240, 256
    arm_names = ("FlatDelay", "DelayBridge")

    state = {}
    ranks = {}
    history = {a: [] for a in arm_names}

    with ThreadPoolExecutor(4) as pool:
        # Birth calibration (same initial genomes paired per zone across both arms!)
        for z in range(5):
            cal_flat = make_sound(base, pool, s_key(0, z, 0, 0), ARMS["FlatDelay"][z], "West", n_lives=2)
            raw = birth(90, min(z, 3), cal_flat.latent)["elite"]
            multi, _ = chrono(raw, np.random.default_rng(s_key(2, z, 0, 0)))
            for a_idx, aname in enumerate(arm_names):
                line = [dict(id=f"{aname}_W{z}/0/{i}", parent=None, arrival=None, local_birth=0) for i in range(8)]
                state[f"{aname}_W{z}"] = Population(multi.copy(), line)

        for g in range(finish_g + 1):
            tic = time.perf_counter()
            step_log = {}
            for a_idx, aname in enumerate(arm_names):
                biomes = ARMS[aname]
                for z in range(5):
                    s = make_sound(base, pool, s_key(1, z, g, 0), biomes[z], "West", n_lives=4)
                    plan = make_plan(z, g, a_idx)
                    keys = [(f"{aname}_W{z}", f"{aname}_W{z}", bool(g and z and g % 4 == 0))]
                    if z == 4 and g > fork:
                        keys.append((f"{aname}_W4_stop", f"{aname}_W4" if g == fork + 1 else f"{aname}_W4_stop", False))
                    for k, origin, mig in keys:
                        old = state[origin]
                        donors = (state[f"{aname}_W{z-1}"], ranks[f"{aname}_W{z-1}"]) if mig else None
                        x, inc = make_pool(old, plan, donors) if g else (old.genes, {})
                        req = (scores(x, s.latent) > 0).cpu().numpy()
                        t = trace(req, s, biomes[z])
                        sel, _, _, fpay, rnk = sweep(t, biomes[z].cost, RES[z], plan)
                        nxt = finish(k, g, x, old, inc, sel)
                        state[k] = nxt
                        ranks[k] = rnk.tolist()
                        chosen_t = t.take(sel)
                        eh = int(chosen_t.hit[:, :, 0].sum()) if False else int(chosen_t.hit[np.broadcast_to(s.outcomes == 0, chosen_t.hit.shape)].sum())
                        lh = int(chosen_t.hit[np.broadcast_to(s.outcomes == 1, chosen_t.hit.shape)].sum())
                        en = max(1, int((s.outcomes == 0).sum()) * 8)
                        ln = max(1, int((s.outcomes == 1).sum()) * 8)
                        alive = int((replay(chosen_t, [biomes[z].cost], RES[z])[0] < 0).sum())
                        net_m = float(fpay.mean() / (UNIT * 100))
                        step_log[k] = dict(E=round(eh / en, 3), L=round(lh / ln, 3), net=round(net_m, 3), alive=alive)

            dt = time.perf_counter() - tic
            if g in (0, 16, 40, 80, 120, 160, 200, 240, 256):
                print(f"g={g:3d} ({dt:.2f}s)", flush=True)
                for aname in arm_names:
                    row_str = " | ".join(
                        f"W{z}:E={step_log[f'{aname}_W{z}']['E']*100:4.1f}%,L={step_log[f'{aname}_W{z}']['L']*100:4.1f}%,net={step_log[f'{aname}_W{z}']['net']:+.2f},al={step_log[f'{aname}_W{z}']['alive']}"
                        for z in range(5)
                    )
                    if g > fork:
                        st = step_log[f"{aname}_W4_stop"]
                        row_str += f" || STOP:E={st['E']*100:4.1f}%,L={st['L']*100:4.1f}%,net={st['net']:+.2f},al={st['alive']}"
                    print(f"  {aname:11s} -> {row_str}", flush=True)
                    history[aname].append(dict(g=g, zones={z: step_log[f"{aname}_W{z}"] for z in range(5)}))

        print("\n=== FINAL Gen 256 STOP-MIGRATION INDEPENDENT 8-LIFE 3-EXAM (W4 = Original West/Coast 1.04s/1.84s, c=2.00) ===", flush=True)
        final_exams = {}
        for aname in arm_names:
            genes = state[f"{aname}_W4_stop"].genes
            np.save(OUT / f"{aname}_W4_stop.npy", genes, allow_pickle=False)
            loc = eval_3exam(base, pool, genes, "West", s_key(10, 4, 256, 0))
            cst = eval_3exam(base, pool, genes, "Coast", s_key(11, 4, 256, 0))
            final_exams[aname] = dict(local_west=loc, orig_coast=cst)
            print(f"\n--- {aname} (W4_stop) ---", flush=True)
            for tag, rows in (("LOCAL_WEST (6/24/70%)", loc), ("ORIG_COAST (25/25/50%)", cst)):
                best = max(rows, key=lambda r: (r["late"], r["net"]))
                avg_l = sum(r["late"] for r in rows) / 8
                avg_e = sum(r["early"] for r in rows) / 8
                avg_n = sum(r["net"] for r in rows) / 8
                al = sum(r["survival"] for r in rows)
                print(
                    f"  {tag:23s}: avg net={avg_n:+.3f} alive={al:2d}/64 E={avg_e*100:5.1f}% L={avg_l*100:5.1f}% | "
                    f"best_late seat#{best['slot']}: role={best['role']} net={best['net']:+.3f} surv={best['survival']}/8 "
                    f"E={best['early']*100:.1f}% L={best['late']*100:.1f}% F={best['false_open']*100:.1f}% "
                    f"swap_L={best['swap_late']*100:.1f}% L_drop={best['late_drop']*100:+.1f}% vs_swap={best['vs_swap_gap']:+.3f}({best['vs_swap_wins']}/8)",
                    flush=True,
                )

    summary = dict(wall_s=round(time.perf_counter() - t0, 1), history=history, final_exams=final_exams)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE in {summary['wall_s']}s -> {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
