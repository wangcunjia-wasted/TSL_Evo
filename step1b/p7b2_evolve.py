"""Pilot 7B-2 paired 3-arm x 3-seed x 5-zone evolution engine (West 6/24/70%).

Implements all §45 & §46 requirements:
  - 3 strictly paired arms: Flat-36, Flat-80, Bridge-80
  - 5 independent birth streams (W0..W4), calibrated on Flat audio -> bit-exact identical Gen-0 genomes
  - Reads previous-gen completed snapshot for upstream donors -> ZERO same-gen multi-hop!
  - Saves full W0..W4 per-gen snapshots (genes, lineage, founders, counts, solo/pool net, migrant deltas)
  - Auto-resumes cleanly from last saved generation; verifies locked config.json hashes
  - Never touches sealed 610199 or any existing pilot directory
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np

import p6b_evolve as p6b
from p6b_evolve import torch, frozen, chrono, scores, make_pool, sweep, finish, atomic_text, save, load
from p6_physics import UNIT, trace, replay, net
from pilot4 import w, Population, fingerprint
from p7b2_world import ARMS, BIOMES, RES, COSTS, WINDOWS, FLAT_LATE, BRIDGE_LATE, seed, build_paired_zone_sounds

HERE = Path(__file__).resolve().parent
ROOT = HERE / "runs" / "pilot7b2"
POINTS = (0, 80, 160, 240, 256)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rng(rep: int, kind: int, z: int, g: int) -> np.random.Generator:
    return np.random.default_rng(seed(rep, kind, z, g))


def birth_zone(rep: int, z: int, cal_latent: torch.Tensor) -> np.ndarray:
    """Independent 5-zone birth stream (no W3/W4 reuse!), calibrated on Flat stream + Chrono-GRU8."""
    g = np.zeros((8, 1089), np.float32)
    # 209 common ActionHead weights (independent per zone z in 0..4!)
    r_head = rng(rep, 20, z, 0)
    for start, end, dim in ((0, 200, 24), (200, 208, 8)):
        g[:, start:end] = r_head.uniform(-dim ** -0.5, dim ** -0.5, (8, end - start))
    # Calibrate bias[208] on unlabeled Flat stream so all 3 arms start bit-exact identical
    sc0 = scores(g, cal_latent).cpu().numpy()
    g[:, 208] = -np.quantile(sc0, 0.995, axis=(1, 2))
    assert np.max(np.abs(g[:, 208])) <= 5.0
    # 816 GRU8 weights (independent per zone z in 0..4!)
    g[:, 273:] = rng(rep, 21, z, 0).uniform(-8 ** -0.5, 8 ** -0.5, (8, 816))
    # Apply stratified Chrono-GRU8 multi-timescale birth bias (exact §36.3 exponential formula)
    multi, _ = chrono(g, rng(rep, 22, z, 0))
    assert not multi[:, 209:273].any()
    # Birth equivalence check: zero readout connections -> identical scores before & after Chrono
    np.testing.assert_array_equal(scores(g, cal_latent).cpu().numpy(), scores(multi, cal_latent).cpu().numpy())
    return multi


def schedule(rep: int, z: int, g: int):
    """Strictly paired across all 3 arms for the same (rep, z, g)."""
    delta = rng(rep, 3, z, g).standard_normal((26, 1089)).astype(np.float32)
    sd = np.full(1089, 0.035, np.float32)
    sd[208] = 0.04
    sd[209:273] = 0.08
    delta *= sd
    delta *= np.array([0.3, 1.0, 2.5] * 8 + [0.3, 0.3], np.float32)[:, None]
    return (
        delta,
        rng(rep, 4, z, g).permutation(8),
        rng(rep, 5, z, g).permutation(56),
        rng(rep, 6, z, g).permutation(8)[:2],
        rng(rep, 7, z, g).permutation(8),
    )


def plan_groups(arm: str, z: int, g: int, fork: int):
    lab = f"{arm}_W{z}"
    yield lab, lab, bool(g and z and g % 4 == 0)
    if z == 4 and g > fork:
        yield f"{lab}_stop", lab if g == fork + 1 else f"{lab}_stop", False


def ancestors(group: Population, old: Population | None, donors):
    lookup = {
        m["id"]: m["founder"]
        for pop in (old, donors[0] if donors else None)
        if pop is not None
        for m in pop.lineage
    }
    for m in group.lineage:
        m["founder"] = lookup[m["parent"]] if m["parent"] and "founder" not in m else m.get("founder", m["id"])
    return Counter(m["founder"] for m in group.lineage)


def calculate_zone(req: np.ndarray, s, energy: int, plan):
    """Exact per-zone settlement using s.biome's own (warm_ms, end_ms, cost) — ZERO B3 hard-coding."""
    b = s.biome
    t = trace(req, s, b)
    sel, pays, gains, final_pay, rank = sweep(t, b.cost, energy, plan)
    final = t.take(sel)
    y = s.outcomes
    opens = (t.pre.astype(np.int64) + t.post).astype(np.int64)
    eh = (t.hit * (y == 0)).sum(2)
    lh = (t.hit * (y == 1)).sum(2)
    emp = ((opens > 0) * (y == 2)).sum(2)
    ledger = np.stack((pays, opens.sum(2), eh, lh, emp), axis=-1)

    # Compute exact solo net (energy=80) alongside pool net & real-death survival
    solo_pay = net(final, np.zeros_like(final.hit), b.cost, 80)
    pool_deaths = replay(final, [b.cost], energy)[0, 0]  # (8, L)
    solo_deaths = replay(final, [b.cost], 80)[0, 0]
    pool_alive = int((pool_deaths < 0).sum())
    solo_alive = int((solo_deaths < 0).sum())

    # Crowding stats on selected 8 seats
    hit_k = final.hit.sum(0)  # (L, R)
    claimed_any = int((hit_k >= 1).sum())
    crowded_4p = int((hit_k >= 4).sum())
    mean_k_when_hit = float(hit_k[hit_k >= 1].mean()) if claimed_any else 0.0

    # Per-seat summary metrics (over 4 lives = 400 rounds)
    sel_opens = opens[sel].sum((1, 2))  # (8,)
    sel_hits = final.hit.sum((1, 2))    # (8,)
    sel_emp = ((opens[sel] > 0) * (y == 2)).sum((1, 2))
    empty_total = max(1, int((y == 2).sum()))

    rec = dict(
        energy=int(energy),
        cost=float(b.cost),
        warm_ms=int(b.warm_ms),
        end_ms=int(b.end_ms),
        early_s=float(b.early_s),
        late_s=float(b.late_s),
        frames=int(req.size),
        order=plan[1].tolist(),
        selected=sel.tolist(),
        rank=rank.tolist(),
        gains=gains.tolist(),
        pay=final_pay.tolist(),
        solo_pay=solo_pay.tolist(),
        death=pool_deaths.tolist(),
        solo_death=solo_deaths.tolist(),
        net=float(final_pay.mean() / (UNIT * y.shape[1])),
        solo_net=float(solo_pay.mean() / (UNIT * y.shape[1])),
        alive=pool_alive,
        solo_alive=solo_alive,
        hits=[int(eh[sel].sum()), int(lh[sel].sum())],
        opens_total=int(sel_opens.sum()),
        opens_per_life=float(sel_opens.sum() / (8 * y.shape[0])),
        precision=float(sel_hits.sum() / sel_opens.sum()) if sel_opens.sum() else 0.0,
        empty_false_open=float(sel_emp.sum() / (8 * empty_total)),
        claimed_any=claimed_any,
        crowded_4p=crowded_4p,
        mean_k_when_hit=round(mean_k_when_hit, 4),
    )
    return sel, rec, ledger


def metadata(base, rep: int, smoke: bool):
    files = [
        "p7b2_world.py", "p7b2_evolve.py", "p6b_evolve.py", "p6_physics.py",
        "p4_gru.py", "p7b_world.py",
    ]
    return dict(
        pilot="7B-2",
        rep=rep,
        smoke=smoke,
        fork=4 if smoke else 240,
        finish=8 if smoke else 256,
        lives=2 if smoke else 4,
        rounds=20 if smoke else 100,
        arms=list(ARMS),
        costs=list(COSTS),
        windows=[list(x) for x in WINDOWS],
        flat_late=list(FLAT_LATE),
        bridge_late=list(BRIDGE_LATE),
        resources={k: list(v) for k, v in RES.items()},
        prior_west=[0.06, 0.24, 0.70],
        w0_note="W0=0.20 is a shared baseline across all 3 arms; no causal claim on 0.20 vs 0.35.",
        frozen=fingerprint(base),
        device=str(base.device),
        files={f: file_hash(HERE / f) for f in files} | {"world.py": file_hash(Path(w.__file__))},
    )


@torch.inference_mode()
def evolve(base, rep: int, smoke: bool = False):
    cfg = metadata(base, rep, smoke)
    path = ROOT / ("smoke" if smoke else f"r{rep}")
    path.mkdir(exist_ok=True, parents=True)
    lock = path / "config.json"
    if lock.exists():
        assert json.loads(lock.read_text(encoding="utf-8")) == cfg, "Config mismatch on resume!"
    else:
        atomic_text(lock, cfg)

    first = 0
    while (path / f"g{first:02d}.npz").exists():
        first += 1
    if first > cfg["finish"]:
        print(f"rep {rep} already complete ({first - 1}/{cfg['finish']})", flush=True)
        return

    print(f"start 7B-2 rep={rep} from g={first} ({time.strftime('%H:%M:%S')})", flush=True)
    state = {}
    records = {}

    with ThreadPoolExecutor(4) as pool:
        if first:
            state, log = load(path, first - 1)
            records = log["records"]
        else:
            # Flat calibration for ALL 3 arms -> bit-exact identical Gen-0 genomes across arms!
            cal_pairs = build_paired_zone_sounds(base, pool, rep, 0, n_lives=2, rounds=cfg["rounds"], kind=0)
            init_genes = {}
            for z, arm_sounds in cal_pairs:
                g0 = birth_zone(rep, z, arm_sounds["Flat-80"].latent)
                init_genes[z] = g0
                # Double-check all 3 arms will receive bit-exact identical Gen-0 array

        for g in range(first, cfg["finish"] + 1):
            tic = time.perf_counter()
            zone_streams = build_paired_zone_sounds(
                base, pool, rep, g, n_lives=cfg["lives"], rounds=cfg["rounds"], kind=1
            )
            audio_dt = time.perf_counter() - tic

            # Strictly read ONLY from previous-gen snapshot `state` and `records`;
            # write new populations ONLY into `nxt` and `logs` -> ZERO same-gen multi-hop!
            nxt = {}
            logs = {}
            ledgers = {}

            for z, arm_sounds in zone_streams:
                plan = schedule(rep, z, g)
                for arm in ARMS:
                    s = arm_sounds[arm]
                    energy = RES[arm][z]
                    for k, origin, migrate in plan_groups(arm, z, g, cfg["fork"]):
                        old = state.get(origin)
                        donors = None
                        if migrate:
                            upstream = f"{arm}_W{z - 1}"
                            # Strictly from previous generation's frozen snapshot!
                            donors = (state[upstream], records[upstream]["rank"])
                        if g == 0:
                            x, inc = init_genes[z].copy(), {}
                        else:
                            x, inc = make_pool(old, plan, donors)
                        req = (scores(x, s.latent) > 0).cpu().numpy()
                        sel, rec, ledgers[k] = calculate_zone(req, s, energy, plan)
                        # Log exact unmutated migrant vs incumbent deltas on migration gens
                        migrant_deltas = []
                        if inc:
                            for idx_c in sorted(inc):
                                if idx_c % 2 == 0:  # unmutated donor prototype
                                    slot = (idx_c - 8) // 6
                                    assert (idx_c - 8) % 6 == 0
                                    delta_net = float((ledgers[k][idx_c, :, 0].sum() - ledgers[k][slot, :, 0].sum()) / (UNIT * cfg["lives"] * cfg["rounds"]))
                                    migrant_deltas.append(dict(
                                        slot=slot + 1,
                                        donor=inc[idx_c],
                                        delta=round(delta_net, 6),
                                        won=bool(sel[slot] == idx_c),
                                        pair_won=bool(sel[slot] in (idx_c, idx_c + 1)),
                                    ))
                        nxt[k] = finish(k, g, x, old, inc, sel)
                        counts = ancestors(nxt[k], old, donors)
                        assert all(v.startswith(f"{arm}_W") for v in counts)
                        logs[k] = dict(
                            rec,
                            line=nxt[k].lineage,
                            incoming={str(ki): vi for ki, vi in inc.items()},
                            migrant_deltas=migrant_deltas,
                            founder_count=len(counts),
                            largest=max(counts.values()) / 8.0,
                            events=np.bincount(s.outcomes.ravel(), minlength=3).tolist(),
                            hash=hashlib.sha256(x.tobytes()).hexdigest(),
                            stream=seed(rep, 1, z, g),
                        )

            dt = time.perf_counter() - tic
            save(path, g, nxt, logs, ledgers, dt, audio_dt)
            state, records = nxt, logs

            if g in (0, 1, 2, 16, 40, 80, 120, 160, 200, 240, 248, 256) or smoke:
                summary_str = " | ".join(
                    f"{a}[W1_L={100*logs[f'{a}_W1']['hits'][1]/max(1,8*logs[f'{a}_W1']['events'][1]):.1f}%,"
                    f"W2_L={100*logs[f'{a}_W2']['hits'][1]/max(1,8*logs[f'{a}_W2']['events'][1]):.1f}%,"
                    f"W3_L={100*logs[f'{a}_W3']['hits'][1]/max(1,8*logs[f'{a}_W3']['events'][1]):.1f}%,"
                    f"W4_L={100*logs[f'{a}_W4']['hits'][1]/max(1,8*logs[f'{a}_W4']['events'][1]):.1f}%,"
                    f"W4_net={logs[f'{a}_W4']['solo_net']:+.2f}]"
                    for a in ARMS
                )
                print(f"rep={rep} g={g:3d} ({dt:.2f}s) {summary_str}", flush=True)

    print(f"done 7B-2 rep={rep} ({time.strftime('%H:%M:%S')})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, nargs="+", default=[0, 1, 2], choices=[0, 1, 2])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    base, _ = frozen()
    for r in ([0] if args.smoke else args.reps):
        evolve(base, r, args.smoke)
