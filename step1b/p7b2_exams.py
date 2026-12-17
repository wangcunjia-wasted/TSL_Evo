"""Pilot 7B-2 read-only exam, uniform-pitch selectivity, W2->W3 single-factor transplant, and interventions.

ZERO hard-coded B3 constants: every replay, trace, and intervention reads exact (warm_ms, end_ms, cost, early_s, late_s)
from the Biome config! Never modifies any evolved genome or touches sealed 610199.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np

import p4_controls as p4c
from p3_core import accounts, metrics
from p6_physics import UNIT, trace, net, replay
from p6b_evolve import torch, frozen, scores, load, atomic_text
from p6b_exams import checks, score_row, pick_local
from pilot4 import w, Sound, encode
from pilot5 import label_trial
from p7b_exams import resident, behavior
from p7b2_world import ARMS, BIOMES, RES, seed, render_biome_life
from p7b2_evolve import ROOT, POINTS, HERE, file_hash, metadata


def pond_biome(t, y: np.ndarray, price: float, energy: int):
    """Exact parameterized pond ledger using zone's OWN price (ZERO B3 cost=2.0 hard-coding!)."""
    price_u = int(round(price * UNIT))
    assert abs(price_u / UNIT - price) < 1e-12, f"Price {price} not exact multiple of 1/{UNIT}"
    k = t.hit.sum(0)
    final = net(t, k - t.hit, price, energy)
    deaths = replay(t, [price], energy)[0, 0]
    q = dict(
        price=float(price),
        energy=int(energy),
        net=float(final.mean() / (UNIT * y.shape[1])),
        net_seats=(final.mean(1) / (UNIT * y.shape[1])).tolist(),
        deaths=deaths.tolist(),
        alive=int((deaths < 0).sum()),
        by_life=(deaths < 0).sum(0).tolist(),
        by_seat=(deaths < 0).sum(1).tolist(),
        extinct=int((deaths >= 0).all(0).sum()),
    )
    # Exact round-by-round chronological cash & live-recipient sharing verification
    cash = np.full((t.hit.shape[0], len(y)), 20 * UNIT, np.int64)
    received = np.zeros_like(k)
    paid = np.zeros_like(k)
    for j in range(y.shape[1]):
        cash -= UNIT + price_u * t.pre[:, :, j].astype(np.int64)
        who = (cash > 0) & (t.hit[:, :, j] > 0)
        n = who.sum(0)
        share = np.minimum(10 * UNIT, energy * UNIT // np.maximum(n, 1))
        cash += who * share
        cash -= price_u * t.post[:, :, j].astype(np.int64)
        received[:, j] = n
        paid[:, j] = n * share
        assert (paid[:, j] <= energy * UNIT).all()
        np.testing.assert_array_equal(cash > 0, (deaths < 0) | (deaths > j + 1))
    for i, lab in enumerate(["early", "late"]):
        count = received[y == i]
        q[lab] = dict(
            events=int(len(count)),
            unclaimed=int((count == 0).sum()),
            histogram=np.bincount(count, minlength=9).tolist(),
            unused=float(len(count) * energy - paid[y == i].sum() / UNIT),
        )
    return q


def replay_events_biome(fire: np.ndarray, events: np.ndarray, biome):
    """Exact chronological event-level settlement using biome's OWN warm_ms, end_ms, and cost (ZERO B3 hard-coding!)."""
    warm_s = int(biome.warm_ms) * w.MS
    end_s = int(biome.end_ms) * w.MS
    cost_u = int(round(biome.cost * 10000))
    row = np.zeros(9, np.int64)
    row[1] = -1
    total, offset, last = 200000, 0, -w.READY
    for n, y, r, _ in events:
        n, y, r = int(n), int(y), int(r)
        total -= 10000
        if total <= 0 and row[1] < 0:
            row[1] = offset * w.HOP
        before = row[3]
        calls = np.flatnonzero(fire[offset:offset + n]) + 1
        for i in np.append(calls, n + 1):
            t = (offset + int(i)) * w.HOP
            if 0 < r <= int(i) * w.HOP:
                if warm_s <= offset * w.HOP + r - last <= end_s:
                    total += 100000
                    row[4 + y] += 1
                    row[8] += int(row[1] < 0)
                r = -1
            if i > n:
                continue
            row[2] += 1
            if t - last >= w.READY:
                last = t
                row[3] += 1
                total -= cost_u
                if row[1] < 0:
                    row[7] += 1
                    if total <= 0:
                        row[1] = t
        row[6] += int(y == 2 and row[3] > before)
        offset += n
    row[0] = total - 200000
    return row


def eval_biome_requests(genes: np.ndarray, sound: Sound):
    """Run forward pass and return binary request matrix (N, L, T) + parameterized accounts."""
    b = sound.biome
    batch = max(1, 224 // len(sound.outcomes))
    req = np.concatenate([
        (scores(genes[i:i + batch], sound.latent) > 0).cpu().numpy()
        for i in range(0, len(genes), batch)
    ])
    rows = accounts(
        req,
        sound.outcomes,
        sound.releases,
        int(b.warm_ms) * w.MS,
        int(b.end_ms) * w.MS,
        int(round(b.cost * 10000)),
        160,
        w.HOP,
        w.READY,
    )
    return req, rows


@torch.inference_mode()
def build_mode_sound(base, pool, key: int, biome, prior_key: str, exam_mode: str, n_lives: int = 8, rounds: int = 100, jitter: bool = False):
    jobs = [
        pool.submit(render_biome_life, key, l, biome, prior_key, exam_mode=exam_mode, rounds=rounds, jitter=jitter)
        for l in range(n_lives)
    ]
    raws, evs = zip(*(j.result() for j in jobs))
    raw_arr = np.stack(raws)
    ev_arr = np.stack(evs)  # (L, R, 4): (n, outcome, release, onset)
    if jitter:
        return raw_arr, ev_arr
    h = encode(base, raw_arr)
    return Sound(h, ev_arr[:, :, 1].copy(), ev_arr[:, :, 2].copy(), ev_arr[:, :, 3].copy(), biome), raw_arr, ev_arr


def eval_selectivity_zone(base, pool, pop, rank, biome, energy: int, key: int, prior_key: str, n_lives: int = 8, rounds: int = 100, cache: dict | None = None):
    """Evaluate all 8 seats of a zone on clued, swap, indep, pitch_900, pitch_2200 + variable-blank gap on rank#1."""
    modes = ("clued", "swap", "indep", "pitch_900", "pitch_2200")
    mode_res = {}
    clued_req = None
    clued_sound = None
    for m in modes:
        ckey = (key, prior_key, m, biome.early_s, biome.late_s, n_lives, rounds)
        if cache is not None and ckey in cache:
            s_cached = cache[ckey]
            s = Sound(s_cached.latent, s_cached.outcomes, s_cached.releases, s_cached.onsets, biome)
        else:
            s, _, _ = build_mode_sound(base, pool, key, biome, prior_key, m, n_lives=n_lives, rounds=rounds)
            if cache is not None:
                cache[ckey] = s
        req, rows = eval_biome_requests(pop.genes, s)
        mode_res[m] = [score_row(r, s.outcomes) for r in rows]
        if m == "clued":
            clued_req, clued_sound = req, s

    y = clued_sound.outcomes
    t = trace(clued_req, clued_sound, biome)
    # Cross-check exact settlement consistency between `accounts` and `p6_physics`
    solo_net_check = net(t, np.zeros_like(t.hit), biome.cost, 80)
    clued_rows = accounts(
        clued_req, y, clued_sound.releases,
        int(biome.warm_ms) * w.MS, int(biome.end_ms) * w.MS, int(round(biome.cost * 10000)),
        160, w.HOP, w.READY,
    )
    np.testing.assert_array_equal(t.hit.sum(2), clued_rows[:, :, 4] + clued_rows[:, :, 5])
    np.testing.assert_array_equal(solo_net_check * 10000, clued_rows[:, :, 0] * UNIT)

    pond_info = pond_biome(t, y, biome.cost, energy)
    # Variable-blank gap check on top-ranked seat of this zone
    top_idx = int(rank[0])
    gkey = ("gap", key + 7, prior_key, biome.early_s, biome.late_s, n_lives, rounds)
    if cache is not None and gkey in cache:
        gap_raw, gap_ev = cache[gkey]
    else:
        gap_raw, gap_ev = build_mode_sound(base, pool, key + 7, biome, prior_key, "clued", n_lives=n_lives, rounds=rounds, jitter=True)
        if cache is not None:
            cache[gkey] = (gap_raw, gap_ev)
    # Prepare events with cut at onset+9 for p4c.predict compatibility (normal mode ignores cuts)
    ev_cut = gap_ev.copy()
    ev_cut[:, :, 3] = gap_ev[:, :, 3] + 9
    gap_scores = p4c.predict(base, pop.genes[top_idx:top_idx + 1], gap_raw, ev_cut, "normal")
    gap_rows = np.stack([replay_events_biome(sc > 0, e, biome) for sc, e in zip(gap_scores, ev_cut)])
    top_gap = metrics(gap_rows, ev_cut[:, :, 1])

    seats_out = []
    for i in range(8):
        entry = {
            "slot": i + 1,
            "line": pop.lineage[i],
            "clued": mode_res["clued"][i],
            "swap": mode_res["swap"][i],
            "indep": mode_res["indep"][i],
            "pitch_900": mode_res["pitch_900"][i],
            "pitch_2200": mode_res["pitch_2200"][i],
            "pond_net": float(pond_info["net_seats"][i]),
            "pond_alive": int(pond_info["by_seat"][i]),
        }
        entry["role"], entry["paired"] = label_trial(entry, y)
        checks(entry, y.shape[1])
        c = entry["clued"]
        opens_total = float(c["opens"] * n_lives)
        hits_total = float(c["early"] * int((y == 0).sum()) + c["late"] * int((y == 1).sum()))
        entry["precision"] = round(hits_total / opens_total, 4) if opens_total > 0 else 0.0
        entry["late_drop"] = round(c["late"] - entry["swap"]["late"], 4)
        entry["early_drop"] = round(c["early"] - entry["swap"]["early"], 4)
        seats_out.append(entry)

    return dict(
        biome=dict(name=biome.name, early_s=biome.early_s, late_s=biome.late_s,
                   warm_ms=biome.warm_ms, end_ms=biome.end_ms, cost=biome.cost, energy=energy),
        rank=list(rank),
        pond=pond_info,
        top_slot=top_idx + 1,
        top_gap=top_gap,
        seats=seats_out,
    )


def transplant_w2_to_w3(base, pool, pop_w2, rank_w2, pop_w3, arm: str, key: int, n_lives: int = 8, rounds: int = 100):
    """Single-factor W2 -> W3 transplant (GPT §45.4 & §46 hard constraints).

    Fixes the EXACT SAME W2 donor (top 2 ranked W2 seats) AND EXACT SAME 7 W3 opponents
    (W3 seats excluding slot 0).
      - only_price   : reuse W2 action trace, change ONLY cost W2(0.85) -> W3(1.35)
      - only_sharing : reuse W2 action trace, counterfactual 36 <-> 80 sharing!
      - only_window  : reuse W2 request trace, re-trace with W3 window (230-560ms)
      - only_delay   : RE-RENDER audio with W3 late_s & RE-FORWARD! Keep W2 window/cost/sharing!
      - full_W3      : complete W3 audio, window, cost, sharing
    """
    b2 = BIOMES[arm][2]
    b3 = BIOMES[arm][3]
    e_arm = RES[arm][2]
    assert e_arm == RES[arm][3]
    e_alt = 80 if e_arm == 36 else 36

    # Build W2 audio and W3 audio (re-rendered when delay differs!)
    s_w2, _, _ = build_mode_sound(base, pool, key, b2, "West", "clued", n_lives=n_lives, rounds=rounds)
    if b2.late_s == b3.late_s and b2.early_s == b3.early_s:
        s_w3 = Sound(s_w2.latent, s_w2.outcomes, s_w2.releases, s_w2.onsets, b3)
    else:
        s_w3, _, _ = build_mode_sound(base, pool, key, b3, "West", "clued", n_lives=n_lives, rounds=rounds)
        # Verify outcomes identical, only Late release moved
        assert np.array_equal(s_w2.outcomes, s_w3.outcomes)

    opponents_g = pop_w3.genes[1:]  # Fixed 7 W3 opponents!
    opp_req_w2 = (scores(opponents_g, s_w2.latent) > 0).cpu().numpy()
    opp_req_w3 = opp_req_w2 if s_w3.latent is s_w2.latent else (scores(opponents_g, s_w3.latent) > 0).cpu().numpy()

    def score_pair(donor_req, opp_req, sound_obj, b_trace, cost_val, energy_val):
        all_req = np.concatenate([donor_req, opp_req], axis=0)  # (8, L, T)
        t_all = trace(all_req, sound_obj, b_trace)
        opp_hits = t_all.hit[1:].sum(0)
        d_sub = t_all.take([0])
        p_net = float(net(d_sub, opp_hits, cost_val, energy_val).mean() / (UNIT * rounds))
        s_net = float(net(d_sub, np.zeros_like(opp_hits), cost_val, 80).mean() / (UNIT * rounds))
        deaths = replay(t_all, [cost_val], energy_val)[0, 0]  # (8, L)
        d_alive = int((deaths[0] < 0).sum())
        y = sound_obj.outcomes
        opens = int((d_sub.pre.astype(np.int64) + d_sub.post).sum())
        eh = int((d_sub.hit[0] * (y == 0)).sum())
        lh = int((d_sub.hit[0] * (y == 1)).sum())
        emp_op = int((((d_sub.pre[0] + d_sub.post[0]) > 0) * (y == 2)).sum())
        # Also score W3 incumbent slot 0 in the same 7-opponent pond for relative delta
        return dict(
            pool_net=round(p_net, 4),
            solo_net=round(s_net, 4),
            pool_alive=d_alive,
            opens_per_life=round(opens / n_lives, 2),
            early_recall=round(eh / max(1, int((y == 0).sum())), 4),
            late_recall=round(lh / max(1, int((y == 1).sum())), 4),
            empty_false_open=round(emp_op / max(1, int((y == 2).sum())), 4),
        )

    # Also compute W3 incumbent (slot 0) on full_W3 against the same 7 opponents
    inc_req_w3 = (scores(pop_w3.genes[0:1], s_w3.latent) > 0).cpu().numpy()
    incumbent_w3 = score_pair(inc_req_w3, opp_req_w3, s_w3, b3, b3.cost, e_arm)

    donors_out = []
    for d_rank_i, d_idx in enumerate(rank_w2[:2]):
        dg = pop_w2.genes[d_idx:d_idx + 1]
        d_req_w2 = (scores(dg, s_w2.latent) > 0).cpu().numpy()
        d_req_w3 = d_req_w2 if s_w3.latent is s_w2.latent else (scores(dg, s_w3.latent) > 0).cpu().numpy()

        b_w2_win_w3 = replace(b2, warm_ms=b3.warm_ms, end_ms=b3.end_ms)
        b_w3_win_w2 = replace(b3, warm_ms=b2.warm_ms, end_ms=b2.end_ms)

        res = dict(
            donor_rank=d_rank_i + 1,
            donor_slot=int(d_idx) + 1,
            donor_id=pop_w2.lineage[d_idx]["id"],
            arm_energy=e_arm,
            alt_energy=e_alt,
            W2_orig=score_pair(d_req_w2, opp_req_w2, s_w2, b2, b2.cost, e_arm),
            only_price=score_pair(d_req_w2, opp_req_w2, s_w2, b2, b3.cost, e_arm),
            only_sharing=score_pair(d_req_w2, opp_req_w2, s_w2, b2, b2.cost, e_alt),
            only_window=score_pair(d_req_w2, opp_req_w2, s_w2, b_w2_win_w3, b2.cost, e_arm),
            only_delay=score_pair(d_req_w3, opp_req_w3, s_w3, b_w3_win_w2, b2.cost, e_arm),
            full_W3=score_pair(d_req_w3, opp_req_w3, s_w3, b3, b3.cost, e_arm),
            incumbent_W3=incumbent_w3,
        )
        res["delta_vs_incumbent_full_W3"] = round(res["full_W3"]["pool_net"] - incumbent_w3["pool_net"], 4)
        donors_out.append(res)
    return donors_out


def run_w4_interventions(base, pool, g_row: np.ndarray, rep: int, biome, n_lives: int = 8, rounds: int = 100):
    """Run full parameterized interventions (normal, gap, sham, gated, all, same_background) on Local West + Orig Coast."""
    out = dict(paired=p4c.same_background(base, g_row, seed(rep, 15, 4, 256)))
    for test, prior_key, kind_id in (("local", "West", 13), ("coast", "Coast", 14)):
        k = seed(rep, kind_id, 4, 256)
        site_res = {}
        for jitter in (False, True):
            res = build_mode_sound(base, pool, k, biome, prior_key, "clued", n_lives=n_lives, rounds=rounds, jitter=jitter)
            raw_arr, ev_arr = res if jitter else (res[1], res[2])
            ev_cut = ev_arr.copy()
            ev_cut[:, :, 3] = ev_arr[:, :, 3] + 9
            modes = ("normal",) if jitter else ("normal", "sham", "gated", "all")
            ref = None
            for mode in modes:
                sc = p4c.predict(base, g_row, raw_arr, ev_cut, mode)
                if mode == "normal":
                    ref = sc
                if mode == "sham":
                    np.testing.assert_array_equal(ref, sc)
                rows = np.stack([replay_events_biome(v > 0, e, biome) for v, e in zip(sc, ev_cut)])
                m = metrics(rows, ev_cut[:, :, 1])
                m["changed_actions"] = int(np.count_nonzero((ref > 0) != (sc > 0)))
                site_res["gap" if jitter else mode] = m
        out[test] = site_res
    # Check official passing criteria for 'late' and 'early'
    out["checks"] = {}
    for kind in ("early", "late"):
        ok_all = True
        for test in ("local", "coast"):
            gap = out[test]["gap"]
            pair = out["paired"]["all"]
            ok = (
                gap["net"] > 0 and gap["survival"] >= 5 and gap["false_open"] <= 0.15 and gap[kind] >= 0.40
                and out[test]["sham"]["changed_actions"] == 0
                and pair["action_disagreements"] == 0
                and pair["max_score_gap"] < 1e-5
            )
            ok_all = ok_all and ok
        out["checks"][kind] = ok_all
    return out


def run_exams_for_rep(base, rep: int, smoke: bool = False):
    path = ROOT / ("smoke" if smoke else f"r{rep}")
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    assert cfg == metadata(base, rep, smoke)
    n_lives, rounds = (2, 20) if smoke else (8, 100)
    pts = (0, 4, 8) if smoke else POINTS

    with ThreadPoolExecutor(4) as pool:
        for t in [*pts, "confirm"]:
            confirm = (t == "confirm")
            g = cfg["finish"] if confirm else int(t)
            target = path / f"exam_{t}.json"
            if target.exists():
                continue
            tic = time.perf_counter()
            pops, log = load(path, g)
            recs = log["records"]
            doc = dict(rep=rep, g=g, confirm=confirm, zones={}, w4_coast={}, transplants={})

            # 1) Selectivity & uniform-pitch panel on W1..W4 (and W4_stop at finish/confirm)
            sound_cache = {}
            for arm in ARMS:
                zones_eval = (4,) if confirm else (1, 2, 3, 4)
                for z in zones_eval:
                    k = f"{arm}_W{z}"
                    key_loc = seed(rep, 8 + int(confirm), z, g)
                    doc["zones"][k] = eval_selectivity_zone(
                        base, pool, pops[k], recs[k]["rank"], BIOMES[arm][z], RES[arm][z],
                        key_loc, "West", n_lives=n_lives, rounds=rounds, cache=sound_cache,
                    )
                    if z == 4:
                        key_cst = seed(rep, 10 + int(confirm), 4, g)
                        doc["w4_coast"][k] = eval_selectivity_zone(
                            base, pool, pops[k], recs[k]["rank"], BIOMES[arm][4], RES[arm][4],
                            key_cst, "Coast", n_lives=n_lives, rounds=rounds, cache=sound_cache,
                        )
                        if g > cfg["fork"]:
                            ks = f"{k}_stop"
                            doc["zones"][ks] = eval_selectivity_zone(
                                base, pool, pops[ks], recs[ks]["rank"], BIOMES[arm][4], RES[arm][4],
                                key_loc, "West", n_lives=n_lives, rounds=rounds, cache=sound_cache,
                            )
                            doc["w4_coast"][ks] = eval_selectivity_zone(
                                base, pool, pops[ks], recs[ks]["rank"], BIOMES[arm][4], RES[arm][4],
                                key_cst, "Coast", n_lives=n_lives, rounds=rounds, cache=sound_cache,
                            )

                # 2) W2 -> W3 single-factor transplant at g in (80, 160, 240, 256) (or smoke g=4,8)
                if not confirm and g > 0:
                    key_tr = seed(rep, 12, 2, g)
                    doc["transplants"][arm] = transplant_w2_to_w3(
                        base, pool, pops[f"{arm}_W2"], recs[f"{arm}_W2"]["rank"],
                        pops[f"{arm}_W3"], arm, key_tr, n_lives=n_lives, rounds=rounds,
                    )

            doc["seconds"] = round(time.perf_counter() - tic, 2)
            atomic_text(target, doc)
            # Crisp progress line
            w4_summary = " | ".join(
                f"{a}:W4_L={max(s['clued']['late'] for s in doc['zones'][f'{a}_W4']['seats'])*100:.1f}%"
                f"(net={max(s['clued']['net'] for s in doc['zones'][f'{a}_W4']['seats']):+.2f})"
                for a in ARMS
            )
            print(f"exam rep={rep} t={t} ({doc['seconds']}s) {w4_summary}", flush=True)

        # 3) Interventions on any qualifying W4 / W4_stop seat at finish + confirm
        if not smoke:
            ctrl_path = path / "controls.json"
            if not ctrl_path.exists():
                screen = json.loads((path / f"exam_{cfg['finish']}.json").read_text(encoding="utf-8"))
                confirm = json.loads((path / "exam_confirm.json").read_text(encoding="utf-8"))
                pops, _ = load(path, cfg["finish"])
                ctrl_out = {}
                for arm in ARMS:
                    for suffix in ("_W4", "_W4_stop"):
                        k = arm + suffix
                        for i in range(8):
                            s_loc = screen["zones"][k]["seats"][i]
                            c_loc = confirm["zones"][k]["seats"][i]
                            s_cst = screen["w4_coast"][k]["seats"][i]
                            c_cst = confirm["w4_coast"][k]["seats"][i]
                            trig = any(
                                behavior(x, "late") or behavior(x, "early") or x["role"] in ("early", "late", "dual")
                                for x in (s_loc, c_loc, s_cst, c_cst)
                            )
                            if trig:
                                tag = f"{k}_{i + 1}"
                                ctrl_out[tag] = run_w4_interventions(
                                    base, pool, pops[k].genes[i:i + 1], rep, BIOMES[arm][4], n_lives=8, rounds=100
                                )
                                print(f"  ctrl rep={rep} {tag} checks={ctrl_out[tag]['checks']}", flush=True)
                atomic_text(ctrl_path, ctrl_out)


def reduce_summary(reps=(0, 1, 2)):
    """Build compact summary JSON & CSVs across all completed reps."""
    summary = {"reps": {}, "passed_late_reps": {a: [] for a in ARMS}, "passed_early_reps": {a: [] for a in ARMS}}
    for rep in reps:
        path = ROOT / f"r{rep}"
        if not (path / "exam_confirm.json").exists():
            continue
        screen = json.loads((path / "exam_256.json").read_text(encoding="utf-8"))
        confirm = json.loads((path / "exam_confirm.json").read_text(encoding="utf-8"))
        ctrls = json.loads((path / "controls.json").read_text(encoding="utf-8")) if (path / "controls.json").exists() else {}
        rep_out = {}
        for arm in ARMS:
            k = f"{arm}_W4_stop"
            loc_s = confirm["zones"][k]["seats"]
            cst_s = confirm["w4_coast"][k]["seats"]
            late_pass_slots = []
            early_pass_slots = []
            for i in range(8):
                sl, cl = screen["zones"][k]["seats"][i], loc_s[i]
                sc, cc = screen["w4_coast"][k]["seats"][i], cst_s[i]
                res_ok = resident(sl, 240)
                cblk = ctrls.get(f"{k}_{i + 1}")
                if res_ok and sl["role"] == "late" and cl["role"] == "late" and sc["role"] == "late" and cc["role"] == "late" and cblk and cblk["checks"]["late"]:
                    late_pass_slots.append(i + 1)
                if res_ok and sl["role"] == "early" and cl["role"] == "early" and sc["role"] == "early" and cc["role"] == "early" and cblk and cblk["checks"]["early"]:
                    early_pass_slots.append(i + 1)
            if late_pass_slots:
                summary["passed_late_reps"][arm].append(rep)
            if early_pass_slots:
                summary["passed_early_reps"][arm].append(rep)

            rep_out[arm] = dict(
                late_pass_slots=late_pass_slots,
                early_pass_slots=early_pass_slots,
                w4_stop_local=dict(
                    mean_net=round(sum(x["clued"]["net"] for x in loc_s) / 8, 4),
                    best_net=round(max(x["clued"]["net"] for x in loc_s), 4),
                    alive_64=sum(x["clued"]["survival"] for x in loc_s),
                    mean_late=round(sum(x["clued"]["late"] for x in loc_s) / 8, 4),
                    best_late=round(max(x["clued"]["late"] for x in loc_s), 4),
                    mean_early=round(sum(x["clued"]["early"] for x in loc_s) / 8, 4),
                    mean_false=round(sum(x["clued"]["false_open"] for x in loc_s) / 8, 4),
                    mean_opens=round(sum(x["clued"]["opens"] for x in loc_s) / 8, 2),
                    p900_late=round(sum(x["pitch_900"]["late"] for x in loc_s) / 8, 4),
                    p2200_late=round(sum(x["pitch_2200"]["late"] for x in loc_s) / 8, 4),
                    p2200_opens=round(sum(x["pitch_2200"]["opens"] for x in loc_s) / 8, 2),
                    top_gap_net=round(confirm["zones"][k]["top_gap"]["net"], 4),
                ),
                w4_stop_coast=dict(
                    mean_net=round(sum(x["clued"]["net"] for x in cst_s) / 8, 4),
                    best_net=round(max(x["clued"]["net"] for x in cst_s), 4),
                    alive_64=sum(x["clued"]["survival"] for x in cst_s),
                    mean_late=round(sum(x["clued"]["late"] for x in cst_s) / 8, 4),
                    best_late=round(max(x["clued"]["late"] for x in cst_s), 4),
                    mean_early=round(sum(x["clued"]["early"] for x in cst_s) / 8, 4),
                    mean_false=round(sum(x["clued"]["false_open"] for x in cst_s) / 8, 4),
                    swap_late=round(sum(x["swap"]["late"] for x in cst_s) / 8, 4),
                    best_late_drop=round(max(x["late_drop"] for x in cst_s), 4),
                ),
                w1_w3_g256={
                    f"W{z}": dict(
                        mean_net=round(sum(x["clued"]["net"] for x in screen["zones"][f"{arm}_W{z}"]["seats"]) / 8, 4),
                        best_net=round(max(x["clued"]["net"] for x in screen["zones"][f"{arm}_W{z}"]["seats"]), 4),
                        alive_64=sum(x["clued"]["survival"] for x in screen["zones"][f"{arm}_W{z}"]["seats"]),
                        mean_late=round(sum(x["clued"]["late"] for x in screen["zones"][f"{arm}_W{z}"]["seats"]) / 8, 4),
                        best_late=round(max(x["clued"]["late"] for x in screen["zones"][f"{arm}_W{z}"]["seats"]), 4),
                        mean_early=round(sum(x["clued"]["early"] for x in screen["zones"][f"{arm}_W{z}"]["seats"]) / 8, 4),
                        mean_false=round(sum(x["clued"]["false_open"] for x in screen["zones"][f"{arm}_W{z}"]["seats"]) / 8, 4),
                        mean_opens=round(sum(x["clued"]["opens"] for x in screen["zones"][f"{arm}_W{z}"]["seats"]) / 8, 2),
                        precision=round(sum(x["precision"] for x in screen["zones"][f"{arm}_W{z}"]["seats"]) / 8, 4),
                        swap_late=round(sum(x["swap"]["late"] for x in screen["zones"][f"{arm}_W{z}"]["seats"]) / 8, 4),
                        p900_opens=round(sum(x["pitch_900"]["opens"] for x in screen["zones"][f"{arm}_W{z}"]["seats"]) / 8, 2),
                        p2200_opens=round(sum(x["pitch_2200"]["opens"] for x in screen["zones"][f"{arm}_W{z}"]["seats"]) / 8, 2),
                    )
                    for z in (1, 2, 3)
                },
                transplant_g240=json.loads((path / "exam_240.json").read_text(encoding="utf-8"))["transplants"][arm],
                transplant_g256=screen["transplants"][arm],
            )
        summary["reps"][str(rep)] = rep_out
    atomic_text(ROOT / "summary.json", summary)
    print("Reduced Pilot 7B-2 summary ->", ROOT / "summary.json", flush=True)
    print("passed_late_reps:", summary["passed_late_reps"], "passed_early_reps:", summary["passed_early_reps"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, nargs="+", default=[0, 1, 2], choices=[0, 1, 2])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reduce-only", action="store_true")
    args = ap.parse_args()
    if args.reduce_only:
        reduce_summary(args.reps)
    else:
        base, _ = frozen()
        for r in ([0] if args.smoke else args.reps):
            run_exams_for_rep(base, r, args.smoke)
        if not args.smoke:
            reduce_summary(args.reps)
