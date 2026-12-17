"""Step 1B-0b (pilot2): Ecological Stepping-Stone Diagnostic (D1 / D2 / D3).

Strictly read-only with respect to step1a/ and step1b/runs/pilot1/.
Never touches the preregistered graduation exam seed (610199).
"""
from dataclasses import dataclass
import json
import math
import time
from pathlib import Path

from probe import (
    HERE, DEVICE, LEN, ROUNDS, SIZE, WIDTH, A_MIN,
    CAL, TRAIN, DIAG, MUT,
    frozen, encode, forward, initial, perturb, w, np, torch,
)
from selection import progress

# Dedicated dev seeds for pilot2 (disjoint from 610101..610106 and graduation 610199)
P2_TRAIN = 610201
P2_DIAG = 610202
P2_MUT = 610203


@dataclass(frozen=True)
class Biome:
    name: str
    early_s: float
    late_s: float
    warm_ms: int
    end_ms: int
    cost: float
    reward: float = 10.0
    bmr: float = 1.0


D0_HARSH = Biome("D0_harsh", 2.00, 4.00, 300, 500, 4.5)
D1_SHORT_EXPENSIVE = Biome("D1_short_c45", 1.04, 1.84, 300, 500, 4.5)
D2_NURSERY = Biome("D2_nursery", 1.04, 1.84, 200, 680, 1.0)


def lerp_biome(a: Biome, b: Biome, frac: float, tag: str) -> Biome:
    f = float(np.clip(frac, 0.0, 1.0))
    return Biome(
        name=tag,
        early_s=a.early_s + f * (b.early_s - a.early_s),
        late_s=a.late_s + f * (b.late_s - a.late_s),
        warm_ms=int(round(a.warm_ms + f * (b.warm_ms - a.warm_ms))),
        end_ms=int(round(a.end_ms + f * (b.end_ms - a.end_ms))),
        cost=a.cost + f * (b.cost - a.cost),
    )


def make_scene_biome(seed: int, life: int, trial: int, biome: Biome):
    """Exact same acoustics & priors as step1a/world.py, with configurable delay."""
    outcome = int(w.rng(seed, life, 1, trial).choice(3, p=w.PRIOR))
    swap = int(w.rng(seed, life, 2, trial).integers(2))
    independent = int(w.rng(seed, life, 3, trial).choice(3, p=w.PRIOR))
    identities = (outcome, 2 if outcome == 2 else swap, independent)
    timing = w.rng(seed, life, 4, trial)
    onset = int(timing.integers(25, 46))
    shifts = timing.integers(-25 * w.MS, 25 * w.MS + 1, size=2)
    delay_s = biome.early_s if outcome == 0 else biome.late_s
    release = None if outcome == 2 else onset * w.HOP + int(round(w.SR * delay_s)) + int(shifts[outcome])
    gen = w.rng(seed, life, 5, trial)
    noise = w.background(gen, w.FRAMES * w.HOP) * gen.uniform(0.80, 1.18)
    sound = w.rng(seed, life, 6, trial)
    shift = sound.uniform(-0.015, 0.015)
    phase = sound.uniform(0, 2 * np.pi)
    tones = np.stack([w.tone(f * (1 + shift), phase, w.CUE * w.HOP, 0.115) for f in (400, 900, 2200)])
    if release is not None:
        noise[release:release + 3 * w.HOP] += w.tone(4800 * (1 + shift), phase, 3 * w.HOP, 0.12)
    return w.Scene(onset, outcome, release, identities, noise, tones)


@dataclass
class BiomeStream:
    latent: torch.Tensor
    outcome: np.ndarray
    release: np.ndarray
    biome: Biome


def build_stream(base, seed: int, first: int, count: int, biome: Biome, exam_idx: int = 0) -> BiomeStream:
    waves, labels, events = [], [], []
    for life in range(first, first + count):
        gain, hist = w.calibration(seed, life)
        x = []
        for j in range(ROUNDS):
            s = make_scene_biome(seed, life, j, biome)
            audio = w.render(s, s.identities[exam_idx])
            x.append(w.hear(audio, gain, hist))
            hist = audio[-2 * w.HOP:]
            labels.append(s.outcome)
            events.append(s.release or -1)
        waves.append(np.concatenate(x))
    hidden = encode(base, waves)
    return BiomeStream(
        latent=hidden,
        outcome=np.reshape(labels, (count, ROUNDS)),
        release=np.reshape(events, (count, ROUNDS)),
        biome=biome,
    )


def replay_biome(fires, truth, release, biome: Biome):
    """Exact same discrete Collector physics with biome cost/warm/end."""
    warm = biome.warm_ms * w.MS
    end = biome.end_ms * w.MS
    ready = w.READY
    cost = biome.cost
    reward = biome.reward
    bmr = biome.bmr

    f_energy = 20.0
    l_energy = 20.0
    l_alive = True
    f_last = -ready
    l_last = -ready
    f_claimed = False
    l_claimed = False
    f_opens = 0
    f_blocked = 0
    good = np.zeros(3, dtype=int)

    ids = np.flatnonzero(fires) + 1
    ends = np.searchsorted(ids, np.arange(1, ROUNDS + 1) * w.FRAMES, side="right")
    start = 0
    frame_offset = 0

    for i, stop in enumerate(ends):
        f_energy -= bmr
        if l_alive:
            l_energy -= bmr
            if l_energy <= 0:
                l_alive = False
        available = int(release[i])
        arriving = frame_offset + available if available > 0 else None
        kind = int(truth[i])
        opens_before = f_opens

        for idx in ids[start:stop]:
            t = int(idx) * w.HOP
            if arriving is not None and arriving <= t:
                if not f_claimed and warm <= arriving - f_last <= end:
                    f_energy += reward
                    f_claimed = True
                    good[kind] += 1
                if l_alive and not l_claimed and warm <= arriving - l_last <= end:
                    l_energy += reward
                    l_claimed = True
                arriving = None
            if t - f_last < ready:
                f_blocked += 1
            else:
                f_last = t
                f_claimed = False
                f_opens += 1
                f_energy -= cost
            if l_alive and t - l_last >= ready:
                l_last = t
                l_claimed = False
                l_energy -= cost
                if l_energy <= 0:
                    l_alive = False

        if arriving is not None:
            if not f_claimed and warm <= arriving - f_last <= end:
                f_energy += reward
                f_claimed = True
                good[kind] += 1
            if l_alive and not l_claimed and warm <= arriving - l_last <= end:
                l_energy += reward
                l_claimed = True

        if kind == 2 and f_opens > opens_before:
            good[2] += 1

        frame_offset += w.FRAMES * w.HOP
        start = stop

    return dict(
        net=(f_energy - 20.0) / ROUNDS,
        alive=int(l_alive),
        requested=int(len(ids)),
        opens=int(f_opens),
        rejected=int(f_blocked),
        early_hits=int(good[0]),
        late_hits=int(good[1]),
        empty_opens=int(good[2]),
    )


def summarize_biome(fires, bstream: BiomeStream):
    rows = [replay_biome(x, y, t, bstream.biome) for x, y, t in zip(fires, bstream.outcome, bstream.release)]
    n = len(rows)
    amounts = np.bincount(bstream.outcome.ravel(), minlength=3)
    tot = lambda k: sum(r[k] for r in rows)
    opens = tot("opens")
    hits = tot("early_hits") + tot("late_hits")
    return dict(
        net=tot("net") / n,
        survival=tot("alive"),
        n_lives=n,
        positive=sum(r["net"] > 0 for r in rows),
        viable=sum(r["alive"] and r["net"] > 0 for r in rows),
        requests=tot("requested") / n,
        opens=opens / n,
        hit_rate=(hits / opens) if opens else 0.0,
        early=tot("early_hits") / max(1, int(amounts[0])),
        late=tot("late_hits") / max(1, int(amounts[1])),
        false_open=tot("empty_opens") / max(1, int(amounts[2])),
    )


def evaluate_biome(g, bstream: BiomeStream, batch: int = 16):
    results = []
    for i in range(0, len(g), batch):
        scores = forward(g[i:i + batch], bstream.latent)[0].cpu().numpy()
        for fire in scores > 0:
            results.append(summarize_biome(fire, bstream))
    return results


def perturb_wide(parents, gen: int, seed_offset: int = 0, scales=(0.25, 1.0, 2.5)):
    """Antithetic multi-scale ES perturbation (supports broader exploration when needed)."""
    rng = np.random.default_rng([P2_MUT + seed_offset, gen])
    n_p = len(parents)
    scale = np.full(602, 0.025)
    scale[208] = 0.015
    scale[409:601] = 0.08
    scale[601] = 0.35
    k = len(scales)
    mult = np.asarray(scales, dtype=np.float32)[None, :, None]
    delta = rng.standard_normal((n_p, k, 602)) * scale[None, None, :] * mult
    delta = delta[:, :, :parents.shape[1]].astype("float32")
    delta = np.stack([delta, -delta], axis=2).reshape(n_p * 2 * k, -1)
    kids = np.repeat(parents, 2 * k, axis=0) + delta
    np.clip(kids[:, :601], -5, 5, out=kids[:, :601])
    if kids.shape[1] == 602:
        np.clip(kids[:, 601], A_MIN, 0.0, out=kids[:, 601])
    return np.vstack([parents, kids])


def run_evolution(
    base,
    heads,
    schedule,
    diag_stream: BiomeStream,
    *,
    tag: str,
    wide: bool = False,
    seed_offset: int = 0,
    n_train_lives: int = 3,
):
    parents = [h.copy() for h in heads]
    n_parents = len(parents[0])
    history = [[], []]
    for gen, biome in enumerate(schedule):
        train_stream = build_stream(base, P2_TRAIN + seed_offset, gen * n_train_lives, n_train_lives, biome, 0)
        for arm in (0, 1):
            if gen == 0:
                pop = parents[arm]
            elif wide:
                pop = perturb_wide(parents[arm], gen, seed_offset=seed_offset)
            else:
                pop = perturb(parents[arm], gen)
            rows = evaluate_biome(pop, train_stream)
            order = sorted(range(len(rows)), key=lambda i: -rows[i]["net"])
            chosen = order[:n_parents]
            parents[arm] = pop[chosen].copy()
            diag_champ = evaluate_biome(parents[arm][:1], diag_stream)[0]
            rec = dict(
                gen=gen,
                biome=biome.name,
                cost=round(biome.cost, 3),
                early_s=round(biome.early_s, 3),
                late_s=round(biome.late_s, 3),
                train_best=round(rows[chosen[0]]["net"], 4),
                train_opens=round(rows[chosen[0]]["opens"], 2),
                train_early=round(rows[chosen[0]]["early"], 3),
                train_late=round(rows[chosen[0]]["late"], 3),
                train_false=round(rows[chosen[0]]["false_open"], 3),
                diag_net=round(diag_champ["net"], 4),
                diag_surv=f"{diag_champ['survival']}/{diag_champ['n_lives']}",
                diag_opens=round(diag_champ["opens"], 2),
                diag_hit_rate=round(diag_champ["hit_rate"], 3),
                diag_early=round(diag_champ["early"], 3),
                diag_late=round(diag_champ["late"], 3),
                diag_false=round(diag_champ["false_open"], 3),
                alpha=round(float(1.0 / (1.0 + math.exp(-float(parents[arm][0, 601])))), 5) if arm == 1 else None,
            )
            history[arm].append(rec)
        if gen in (0, 2, 6, 12, 18, 24) or gen == len(schedule) - 1 or gen % 15 == 0:
            p0, p1 = history[0][-1], history[1][-1]
            print(
                f"[{tag} g={gen:03d} {biome.name} c={biome.cost:.2f}] "
                f"P0 diag={p0['diag_net']:+.3f} (surv={p0['diag_surv']} op={p0['diag_opens']:.1f} E={p0['diag_early']:.2f} L={p0['diag_late']:.2f} F={p0['diag_false']:.2f}) | "
                f"P1 diag={p1['diag_net']:+.3f} (surv={p1['diag_surv']} op={p1['diag_opens']:.1f} E={p1['diag_early']:.2f} L={p1['diag_late']:.2f} F={p1['diag_false']:.2f} a={p1['alpha']})",
                flush=True,
            )
    return parents, history


def eval_three_exams(base, champions, biome: Biome, n_lives: int = 8):
    out = {}
    exams = [build_stream(base, P2_DIAG + 50, 0, n_lives, biome, idx) for idx in range(3)]
    for arm, champ in enumerate(champions):
        name = f"P{arm}"
        res = {}
        for ename, st in zip(w.EXAMS, exams):
            res[ename] = evaluate_biome(champ[:1], st)[0]
        res["delta_clued_swap"] = round(res["clued"]["net"] - res["swap"]["net"], 4)
        res["delta_swap_indep"] = round(res["swap"]["net"] - res["indep"]["net"], 4)
        out[name] = res
    return out


def main():
    t0 = time.perf_counter()
    out_dir = HERE / "runs" / "pilot2"
    out_dir.mkdir(parents=True, exist_ok=True)
    base, _ = frozen()

    # Exact same initial calibrated heads as pilot1 (unlabeled calibration on CAL)
    cal = build_stream(base, CAL, 0, 2, D0_HARSH, 0).latent
    heads = initial(cal)

    diag_d1 = build_stream(base, P2_DIAG, 0, 4, D1_SHORT_EXPENSIVE, 0)
    diag_d2 = build_stream(base, P2_DIAG, 0, 4, D2_NURSERY, 0)
    diag_d0 = build_stream(base, P2_DIAG, 0, 4, D0_HARSH, 0)

    summary = {}

    print("\n=== 1) D1: Short Delay ONLY (1.04s/1.84s, 200ms, c=4.5) — Pure-Select ===", flush=True)
    p_d1, h_d1 = run_evolution(base, heads, [D1_SHORT_EXPENSIVE] * 25, diag_d1, tag="D1", wide=False, seed_offset=10)
    summary["D1"] = dict(final_P0=h_d1[0][-1], final_P1=h_d1[1][-1], history=h_d1)

    print("\n=== 2) D2: Shallow-Water Nursery (1.04s/1.84s, 480ms, c=1.0) — Exact pilot1 ES (8/32) ===", flush=True)
    p_d2, h_d2 = run_evolution(base, heads, [D2_NURSERY] * 25, diag_d2, tag="D2_std", wide=False, seed_offset=20)
    d2_std_exams = eval_three_exams(base, p_d2, D2_NURSERY, n_lives=8)
    summary["D2_std"] = dict(final_P0=h_d2[0][-1], final_P1=h_d2[1][-1], exams=d2_std_exams, history=h_d2)
    print("D2_std 3-exam (8 lives):", json.dumps(d2_std_exams, indent=2), flush=True)

    # Check if standard D2 broke silence; if not, run optimizer-scale check on D2!
    d2_broke = max(h_d2[0][-1]["diag_net"], h_d2[1][-1]["diag_net"]) > -0.5
    d2_best_parents = p_d2
    if not d2_broke:
        print("\n=== 2b) D2_wide: Nursery with wider multi-scale ES (8 parents x 48 kids, wider scales) ===", flush=True)
        p_d2w, h_d2w = run_evolution(base, heads, [D2_NURSERY] * 35, diag_d2, tag="D2_wide", wide=True, seed_offset=30)
        d2w_exams = eval_three_exams(base, p_d2w, D2_NURSERY, n_lives=8)
        summary["D2_wide"] = dict(final_P0=h_d2w[0][-1], final_P1=h_d2w[1][-1], exams=d2w_exams, history=h_d2w)
        print("D2_wide 3-exam (8 lives):", json.dumps(d2w_exams, indent=2), flush=True)
        d2_broke = max(h_d2w[0][-1]["diag_net"], h_d2w[1][-1]["diag_net"]) > -0.5
        d2_best_parents = p_d2w
        use_wide_for_d3 = True
    else:
        use_wide_for_d3 = False

    # Also test D2_wide regardless if we want to compare convergence speed, or go straight to D3 if D2 already succeeded!
    if d2_broke:
        print("\n=== 3) D3: Smooth Ecological Succession (D2 -> Harsh Step 1A 2s/4s, 200ms, c=4.5) ===", flush=True)
        # 20 gens nursery warmup + 45 gens smooth drift + 35 gens pure Step 1A harsh world = 100 gens!
        sched_d3 = (
            [D2_NURSERY] * 15
            + [lerp_biome(D2_NURSERY, D0_HARSH, (k + 1) / 45.0, f"drift_{k+1:02d}") for k in range(45)]
            + [D0_HARSH] * 40
        )
        p_d3, h_d3 = run_evolution(
            base, d2_best_parents, sched_d3, diag_d0,
            tag="D3", wide=True, seed_offset=40, n_train_lives=3,
        )
        d3_harsh_exams = eval_three_exams(base, p_d3, D0_HARSH, n_lives=8)
        summary["D3"] = dict(
            final_P0=h_d3[0][-1],
            final_P1=h_d3[1][-1],
            harsh_3exam_8lives=d3_harsh_exams,
            history=h_d3,
        )
        np.save(out_dir / "D3_P0_final.npy", p_d3[0], allow_pickle=False)
        np.save(out_dir / "D3_P1_final.npy", p_d3[1], allow_pickle=False)
        print("\nD3 FINAL on ORIGINAL HARSH Step 1A (2s/4s, 200ms, c=4.5) — 8-life 3-exam:", flush=True)
        print(json.dumps(d3_harsh_exams, indent=2), flush=True)

    summary["wall_seconds"] = round(time.perf_counter() - t0, 2)
    (out_dir / "pilot2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nDONE in {summary['wall_seconds']}s -> {out_dir / 'pilot2_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
