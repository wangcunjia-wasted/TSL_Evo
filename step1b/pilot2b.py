"""Step 1B-0b2 (pilot2b): Primordial Tidepool (c/R < p_random) -> Ecological Succession -> Step 1A Harsh World.

Tests the exact Primordial Soup Condition (c = 0.35 < 0.375 random expected reward)
with 100% Pure-Select (zero supervised labels, zero bin-reserves) and 4-phase
ecological migration ending in 30 full generations on the UNCHANGED Step 1A world.
"""
import json
import math
import time
from pathlib import Path

from probe import (
    HERE, DEVICE, ROUNDS, WIDTH, A_MIN, CAL,
    frozen, forward, w, np, torch,
)
from pilot2 import (
    Biome, D0_HARSH, lerp_biome, build_stream, evaluate_biome, eval_three_exams,
    P2_TRAIN, P2_DIAG, P2_MUT,
)

TIDEPOOL = Biome("tidepool", 1.04, 1.84, 200, 680, 0.35)
COASTAL = Biome("coastal", 1.04, 1.84, 240, 540, 2.50)

N_PARENTS = 12


def initial_pop(cal_latent, n_parents: int = N_PARENTS, seed_offset: int = 100):
    rng = np.random.default_rng([P2_MUT + seed_offset, 0])
    g = np.zeros((n_parents, 602), np.float32)
    for start, end, dim in ((0, 200, 24), (200, 208, 8), (209, 409, 24)):
        g[:, start:end] = rng.uniform(-dim ** -0.5, dim ** -0.5, (n_parents, end - start))
    a = np.exp(rng.uniform(np.log(0.005), np.log(0.5), n_parents))
    g[:, 601] = np.log(a / (1.0 - a))
    result = []
    for width in WIDTH:
        z = g[:, :width].copy()
        scores = forward(z, cal_latent)[0].cpu().numpy()
        # Same unlabeled 99.5% birth calibration (no labels/rewards)
        z[:, 208] = -np.quantile(scores, 0.995, axis=(1, 2))
        result.append(z)
    np.testing.assert_array_equal(result[0], result[1][:, :209])
    return result


def perturb_es(parents, gen: int, seed_offset: int = 100):
    rng = np.random.default_rng([P2_MUT + seed_offset, gen])
    n_p = len(parents)
    scales = (0.3, 1.0, 2.5)
    base_scale = np.full(602, 0.035)
    base_scale[208] = 0.04
    base_scale[409:601] = 0.08
    base_scale[601] = 0.35
    k = len(scales)
    mult = np.asarray(scales, dtype=np.float32)[None, :, None]
    delta = rng.standard_normal((n_p, k, 602)) * base_scale[None, None, :] * mult
    delta = delta[:, :, :parents.shape[1]].astype("float32")
    delta = np.stack([delta, -delta], axis=2).reshape(n_p * 2 * k, -1)
    kids = np.repeat(parents, 2 * k, axis=0) + delta
    np.clip(kids[:, :601], -5.0, 5.0, out=kids[:, :601])
    if kids.shape[1] == 602:
        np.clip(kids[:, 601], A_MIN, 0.0, out=kids[:, 601])
    return np.vstack([parents, kids])


def main():
    t0 = time.perf_counter()
    out_dir = HERE / "runs" / "pilot2b"
    out_dir.mkdir(parents=True, exist_ok=True)
    base, _ = frozen()

    cal = build_stream(base, CAL, 0, 2, D0_HARSH, 0).latent
    parents = initial_pop(cal)

    # 4-Phase ecological succession (125 gens total):
    # Phase 1 (0..24):   Tidepool (c=0.35, 1.04/1.84s, 480ms) — break silence & wake up
    # Phase 2 (25..54):  Cost & window tightening (c: 0.35->2.50, 480->300ms, still 1.04/1.84s) — learn Cue ID!
    # Phase 3 (55..94):  Delay stretch + scarcity (1.04/1.84->2.0/4.0s, 300->200ms, c: 2.50->4.50)
    # Phase 4 (95..124): Pure UNCHANGED Step 1A Harsh World (2.0/4.0s, 200ms, c=4.50)
    schedule = (
        [TIDEPOOL] * 25
        + [lerp_biome(TIDEPOOL, COASTAL, (k + 1) / 30.0, f"p2_cost_{k+1:02d}") for k in range(30)]
        + [lerp_biome(COASTAL, D0_HARSH, (k + 1) / 40.0, f"p3_stretch_{k+1:02d}") for k in range(40)]
        + [D0_HARSH] * 30
    )

    diag_tide = build_stream(base, P2_DIAG + 10, 0, 4, TIDEPOOL, 0)
    diag_coast = build_stream(base, P2_DIAG + 10, 0, 4, COASTAL, 0)
    diag_harsh = build_stream(base, P2_DIAG + 10, 0, 4, D0_HARSH, 0)

    history = [[], []]
    checkpoints = {}

    for gen, biome in enumerate(schedule):
        # 4 training lives per gen to reduce selection noise
        train_stream = build_stream(base, P2_TRAIN + 100, gen * 4, 4, biome, 0)
        # Pick phase-matched diagnostic stream for readable live logging
        if gen < 25:
            diag_s = diag_tide
        elif gen < 55:
            diag_s = diag_coast
        else:
            diag_s = diag_harsh

        for arm in (0, 1):
            pop = parents[arm] if gen == 0 else perturb_es(parents[arm], gen)
            rows = evaluate_biome(pop, train_stream)
            order = sorted(range(len(rows)), key=lambda i: -rows[i]["net"])
            chosen = order[:N_PARENTS]
            parents[arm] = pop[chosen].copy()
            tr = rows[chosen[0]]
            dg = evaluate_biome(parents[arm][:1], diag_s)[0]
            rec = dict(
                gen=gen,
                biome=biome.name,
                cost=round(biome.cost, 3),
                early_s=round(biome.early_s, 3),
                late_s=round(biome.late_s, 3),
                train_net=round(tr["net"], 4),
                train_surv=f"{tr['survival']}/{tr['n_lives']}",
                train_opens=round(tr["opens"], 2),
                train_hit_rate=round(tr["hit_rate"], 3),
                train_early=round(tr["early"], 3),
                train_late=round(tr["late"], 3),
                train_false=round(tr["false_open"], 3),
                diag_biome=diag_s.biome.name,
                diag_net=round(dg["net"], 4),
                diag_surv=f"{dg['survival']}/{dg['n_lives']}",
                diag_opens=round(dg["opens"], 2),
                diag_hit_rate=round(dg["hit_rate"], 3),
                diag_early=round(dg["early"], 3),
                diag_late=round(dg["late"], 3),
                diag_false=round(dg["false_open"], 3),
                alpha=round(float(1.0 / (1.0 + math.exp(-float(parents[arm][0, 601])))), 5) if arm == 1 else None,
            )
            history[arm].append(rec)

        if gen in (0, 2, 5, 10, 18, 24, 34, 44, 54, 64, 74, 84, 94, 104, 114, 124):
            p0, p1 = history[0][-1], history[1][-1]
            print(
                f"[g={gen:03d} {biome.name:12s} c={biome.cost:.2f} {biome.early_s:.2f}/{biome.late_s:.2f}s] "
                f"P0 tr={p0['train_net']:+.3f}(op={p0['train_opens']:.0f},E={p0['train_early']:.2f},L={p0['train_late']:.2f},F={p0['train_false']:.2f}) "
                f"| P1 tr={p1['train_net']:+.3f}(op={p1['train_opens']:.0f},E={p1['train_early']:.2f},L={p1['train_late']:.2f},F={p1['train_false']:.2f},a={p1['alpha']})",
                flush=True,
            )

        # Save 3-exam checkpoints at end of Phase 1 (24), Phase 2 (54), Phase 4 (124)
        if gen == 24:
            checkpoints["end_phase1_tidepool"] = eval_three_exams(base, parents, TIDEPOOL, n_lives=8)
            print("  >> End Phase 1 (Tidepool 3-exam):", json.dumps(checkpoints["end_phase1_tidepool"]), flush=True)
        elif gen == 54:
            checkpoints["end_phase2_coastal"] = eval_three_exams(base, parents, COASTAL, n_lives=8)
            print("  >> End Phase 2 (Coastal 3-exam):", json.dumps(checkpoints["end_phase2_coastal"]), flush=True)
        elif gen == 124:
            checkpoints["end_phase4_harsh_step1a"] = eval_three_exams(base, parents, D0_HARSH, n_lives=8)
            print("  >> End Phase 4 (ORIGINAL STEP 1A HARSH 3-exam):", json.dumps(checkpoints["end_phase4_harsh_step1a"], indent=2), flush=True)

    np.save(out_dir / "P0_final.npy", parents[0], allow_pickle=False)
    np.save(out_dir / "P1_final.npy", parents[1], allow_pickle=False)
    summary = dict(
        checkpoints=checkpoints,
        history=history,
        wall_seconds=round(time.perf_counter() - t0, 2),
    )
    (out_dir / "pilot2b_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nDONE in {summary['wall_seconds']}s -> {out_dir / 'pilot2b_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
