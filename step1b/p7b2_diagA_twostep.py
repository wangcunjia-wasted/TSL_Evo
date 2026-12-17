"""Pilot 7B-2 Diagnosis A (Part 2): 2-Step Mutation Scan + Matched Variance-Sum Large-Step Control + Original Pond Replay.

Strictly follows GPT §§50-51:
  - All 9 g=256 continuous-migration W4 Late seats (r0: 3,4,5,7; r1: 3,4,8; r2: 4,7).
  - Step-1 screen on KIND_2STEP_SCR (1,536 1-step mutants/seat, exact 3-tier antithetic operator):
      classifies mutants by unrounded integer gain sum into strict_up (>0), exact_tie (==0), temp_dip (<0).
  - Selects 16 structured Step-1 intermediates per seat (up to 8 strict_up/non-worse + 8 temp_dip covering
    first_open, first_two_open, and reduced-opens active mutants).
  - Step-2 search: 16 intermediates x 96 mutants (16 antithetic pairs x 3 scales) = 1,536 endpoints/seat (13,824 total).
  - Matched Large-Step 1-step control: 1,536 endpoints/seat (13,824 total) with variance-sum scale
    s_eff = sqrt(s1^2 + s2^2); logs actual post-clip L2 parameter distances for both!
  - Independent confirm on untouched KIND_2STEP_CFM (480/600/720ms cooldowns, W3 & W4, all §51.2 metrics).
  - Original Pond 2-step competitive selection replay (p6b_evolve.sweep, 4 lives x 100 rounds, exact E_pool=80/36)
    from real g=256 8-seat snapshots on KIND_POND_STEP1 & KIND_POND_STEP2; separates natural survival vs counterfactual.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import time
import numpy as np

from p6b_evolve import frozen, scores, load, clip, atomic_text
from p7b2_world import BIOMES, RES, seed
from p7b2_evolve import ROOT
from p7b2_exams import build_mode_sound
from p7b2_step1_scan import discover_nine_seats
from p7b2_diagA_core import (
    KIND_2STEP_SCR, KIND_2STEP_CFM, KIND_2STEP_RNG, KIND_POND_STEP1, KIND_POND_STEP2,
    SCALES, seed_registry_table, eval_events_detailed, summarize_detailed, detailed_item,
    eval_cooldown_battery, make_plan_for_gen, replay_pond_step,
)
from pilot4 import w

STEP1_PAIRS_PER_SCALE = 256   # 256*2*3 = 1,536 Step-1 mutants/seat
N_INTERMEDIATES = 16          # 8 strict_up + 8 temp_dip
STEP2_PAIRS_PER_SCALE = 16    # 16*2*3 = 96 Step-2 mutants/intermediate -> 16*96 = 1,536 endpoints/seat!


def base_sd():
    sd = np.full(1089, 0.035, np.float32)
    sd[208] = 0.04
    sd[209:273] = 0.08
    return sd


def forward_fire(genes: np.ndarray, latent, batch: int = 32):
    parts = []
    for i in range(0, len(genes), batch):
        parts.append((scores(genes[i:i + batch], latent) > 0).cpu().numpy())
    return np.concatenate(parts, axis=0)


def eval_w4_w3(fire: np.ndarray, events: np.ndarray, biome_w4, biome_w3):
    y = events[:, :, 1]
    r4 = eval_events_detailed(fire, events, int(biome_w4.warm_ms) * w.MS, int(biome_w4.end_ms) * w.MS, int(round(biome_w4.cost * 10000)), w.HOP, w.READY)
    r3 = eval_events_detailed(fire, events, int(biome_w3.warm_ms) * w.MS, int(biome_w3.end_ms) * w.MS, int(round(biome_w3.cost * 10000)), w.HOP, w.READY)
    return summarize_detailed(r4, y), summarize_detailed(r3, y)


def generate_step1(parent: np.ndarray, rng: np.random.Generator):
    sd = base_sd()
    muts = [parent[None, :].astype(np.float32)]
    raw_deltas = [np.zeros(1089, dtype=np.float32)]
    meta = [dict(idx=0, is_parent=True, scale=0.0, sign=0)]
    idx = 1
    for sc in SCALES:
        raw = rng.standard_normal((STEP1_PAIRS_PER_SCALE, 1089)).astype(np.float32) * sd * np.float32(sc)
        pos = clip(parent[None, :] + raw)
        neg = clip(parent[None, :] - raw)
        stacked = np.stack((pos, neg), axis=1).reshape(2 * STEP1_PAIRS_PER_SCALE, 1089)
        muts.append(stacked)
        for p in range(STEP1_PAIRS_PER_SCALE):
            raw_deltas.append(raw[p])
            meta.append(dict(idx=idx, is_parent=False, scale=sc, sign=+1))
            idx += 1
            raw_deltas.append(raw[p])
            meta.append(dict(idx=idx, is_parent=False, scale=sc, sign=-1))
            idx += 1
    return np.concatenate(muts, axis=0), raw_deltas, meta


def pick_intermediates(m4: dict):
    """Select 16 structured Step-1 intermediates: up to 8 strict_up/non-worse + remaining from temp_dip."""
    p_gain = int(m4["raw_gain_sum"][0])
    p_opl = float(m4["opens_per_late"][0])
    M = len(m4["raw_gain_sum"]) - 1
    m_ids = np.arange(1, M + 1)
    gains = m4["raw_gain_sum"][1:]

    strict_up = m_ids[gains > p_gain]
    exact_tie = m_ids[gains == p_gain]
    temp_dip = m_ids[gains < p_gain]

    counts = dict(strict_up=int(len(strict_up)), exact_tie=int(len(exact_tie)), temp_dip=int(len(temp_dip)))
    chosen = []
    chosen_set = set()

    def add_best(pool_ids, key_fn, limit, group_tag, reason):
        if len(pool_ids) == 0:
            return
        ranked = sorted([int(i) for i in pool_ids if int(i) not in chosen_set], key=key_fn, reverse=True)
        for i in ranked[:limit]:
            chosen.append(dict(
                step1_idx=i,
                bucket="strict_up" if gains[i - 1] > p_gain else ("exact_tie" if gains[i - 1] == p_gain else "temp_dip"),
                group=group_tag,
                reason=reason,
                int_delta_vs_parent=int(gains[i - 1] - p_gain),
            ))
            chosen_set.add(i)

    # 1) Group A: up to 8 strict_up (active Late >= 20% prioritized for net, f12, f1, then overall strict_up)
    su_act = [i for i in strict_up if m4["late_recall"][i] >= 0.20]
    add_best(su_act, lambda i: (m4["first_two_open_late_hit_rate"][i], m4["solo_net"][i]), 2, "strict_up", "su_top_f12")
    add_best(su_act, lambda i: (m4["first_open_late_hit_rate"][i], m4["solo_net"][i]), 2, "strict_up", "su_top_f1")
    add_best(su_act, lambda i: (m4["raw_gain_sum"][i], m4["late_recall"][i]), 4, "strict_up", "su_top_net_active")
    # Fill remaining strict_up slots (up to 8) from any strict_up (even low-recall / silent-leaning)
    rem_su = max(0, 8 - len(chosen))
    if rem_su:
        add_best(strict_up, lambda i: (m4["raw_gain_sum"][i], m4["late_recall"][i]), rem_su, "strict_up", "su_top_net_any")

    # 2) Group B: temp_dip intermediates (fill up to 16 total!) covering f1, f12, and reduced-opens active mutants
    td_sane = [i for i in temp_dip if m4["solo_net"][i] > -2.5]
    add_best(td_sane, lambda i: (m4["first_open_late_hit_rate"][i], m4["solo_net"][i]), 3, "temp_dip", "td_top_f1")
    add_best(td_sane, lambda i: (m4["first_two_open_late_hit_rate"][i], m4["solo_net"][i]), 3, "temp_dip", "td_top_f12")
    td_less = [i for i in td_sane if m4["late_recall"][i] >= 0.25 and m4["opens_per_late"][i] < p_opl - 0.20]
    add_best(td_less, lambda i: (m4["solo_net"][i], -m4["opens_per_late"][i]), 2, "temp_dip", "td_less_open_active")
    rem_all = N_INTERMEDIATES - len(chosen)
    if rem_all > 0:
        add_best(td_sane, lambda i: (m4["solo_net"][i], m4["first_two_open_late_hit_rate"][i]), rem_all, "temp_dip", "td_fill_net")
    assert len(chosen) == N_INTERMEDIATES, f"Expected {N_INTERMEDIATES}, got {len(chosen)}"
    return chosen, counts


def generate_step2_and_matched_large(parent: np.ndarray, step1_genes: np.ndarray, step1_meta: list,
                                     intermediates: list, rng: np.random.Generator):
    """Generate 1,536 Step-2 endpoints + 1,536 variance-sum matched Large-Step 1-step endpoints."""
    sd = base_sd()
    s2_genes_list = []
    s2_meta = []
    s2_raw_deltas = []

    lg_genes_list = []
    lg_meta = []

    for mid_slot, inter in enumerate(intermediates):
        s1_idx = inter["step1_idx"]
        g_mid = step1_genes[s1_idx]
        sc1 = step1_meta[s1_idx]["scale"]
        for sc2 in SCALES:
            raw2 = rng.standard_normal((STEP2_PAIRS_PER_SCALE, 1089)).astype(np.float32) * sd * np.float32(sc2)
            pos2 = clip(g_mid[None, :] + raw2)
            neg2 = clip(g_mid[None, :] - raw2)
            st2 = np.stack((pos2, neg2), axis=1).reshape(2 * STEP2_PAIRS_PER_SCALE, 1089)
            s2_genes_list.append(st2)

            # Variance-sum matched Large-Step control: s_eff = sqrt(sc1^2 + sc2^2)!
            sc_eff = float(np.sqrt(sc1 ** 2 + sc2 ** 2))
            raw_lg = rng.standard_normal((STEP2_PAIRS_PER_SCALE, 1089)).astype(np.float32) * sd * np.float32(sc_eff)
            pos_lg = clip(parent[None, :] + raw_lg)
            neg_lg = clip(parent[None, :] - raw_lg)
            st_lg = np.stack((pos_lg, neg_lg), axis=1).reshape(2 * STEP2_PAIRS_PER_SCALE, 1089)
            lg_genes_list.append(st_lg)

            for p in range(STEP2_PAIRS_PER_SCALE):
                for sgn, ep_i in ((+1, 2 * p), (-1, 2 * p + 1)):
                    s2_raw_deltas.append(raw2[p])
                    s2_meta.append(dict(
                        mid_slot=mid_slot,
                        step1_idx=s1_idx,
                        bucket=inter["bucket"],
                        group=inter["group"],
                        scale1=sc1,
                        scale2=sc2,
                        sign2=sgn,
                        l2_from_parent=round(float(np.linalg.norm(st2[ep_i] - parent)), 4),
                        l2_step2=round(float(np.linalg.norm(st2[ep_i] - g_mid)), 4),
                    ))
                    lg_meta.append(dict(
                        matched_mid_slot=mid_slot,
                        scale1=sc1,
                        scale2=sc2,
                        scale_eff=round(sc_eff, 4),
                        sign=sgn,
                        l2_from_parent=round(float(np.linalg.norm(st_lg[ep_i] - parent)), 4),
                    ))

    return (
        np.concatenate(s2_genes_list, axis=0), s2_raw_deltas, s2_meta,
        np.concatenate(lg_genes_list, axis=0), lg_meta,
    )


def select_confirm_subset(m4: dict, m3: dict, p_w4_net: float, p_f1: float, p_f12: float, p_opl: float):
    """Select generous candidate set strictly on screen for locked confirm evaluation."""
    N = len(m4["solo_net"])
    cands = set()
    # Any W4 or W3 net > -0.60, or f1 >= 0.03, or f12 >= 0.05
    for i in range(N):
        if (
            m4["solo_net"][i] > -0.60
            or m3["solo_net"][i] > -0.10
            or m4["first_open_late_hit_rate"][i] >= 0.03
            or m4["first_two_open_late_hit_rate"][i] >= 0.05
            or (m4["first_two_open_late_hit_rate"][i] > p_f12 + 1e-9 and m4["solo_net"][i] > p_w4_net + 1e-9 and m4["opens_per_late"][i] < p_opl - 1e-9)
        ):
            cands.add(i)
    # Top 12 active W4 net (late_recall >= 0.20), Top 12 W3 net (late >= 0.20), Top 12 f1, Top 12 f12, Top 8 exact_one_open
    act4 = [i for i in range(N) if m4["late_recall"][i] >= 0.20]
    for i in sorted(act4, key=lambda x: -m4["solo_net"][x])[:12]:
        cands.add(i)
    act3 = [i for i in range(N) if m3["late_recall"][i] >= 0.20]
    for i in sorted(act3, key=lambda x: -m3["solo_net"][x])[:12]:
        cands.add(i)
    for i in np.argsort(-m4["first_open_late_hit_rate"])[:12]:
        cands.add(int(i))
    for i in np.argsort(-m4["first_two_open_late_hit_rate"])[:12]:
        cands.add(int(i))
    for i in np.argsort(-m4["exact_one_open_hit_rate"])[:8]:
        cands.add(int(i))
    return sorted(cands)


def main():
    tic = time.perf_counter()
    reg = seed_registry_table((0, 1, 2))
    seats_9 = discover_nine_seats()
    base, _ = frozen()
    biome_w4 = BIOMES["Flat-80"][4]
    biome_w3 = BIOMES["Flat-80"][3]

    out = {
        "seed_registry": reg,
        "budget": dict(
            step1_screen_per_seat=STEP1_PAIRS_PER_SCALE * 2 * len(SCALES),
            intermediates_per_seat=N_INTERMEDIATES,
            step2_endpoints_per_seat=N_INTERMEDIATES * STEP2_PAIRS_PER_SCALE * 2 * len(SCALES),
            large_step_endpoints_per_seat=N_INTERMEDIATES * STEP2_PAIRS_PER_SCALE * 2 * len(SCALES),
            total_step2_endpoints=9 * N_INTERMEDIATES * STEP2_PAIRS_PER_SCALE * 2 * len(SCALES),
            total_large_step_endpoints=9 * N_INTERMEDIATES * STEP2_PAIRS_PER_SCALE * 2 * len(SCALES),
            note="Endpoint eval budget strictly matched (1,536 vs 1,536 per seat); Step-1 screen overhead (1,536/seat) listed separately.",
        ),
        "by_rep": {},
        "seats": {},
    }
    csv_pond_rows = []

    with ThreadPoolExecutor(4) as pool:
        for rep in (0, 1, 2):
            rep_seats = [x for x in seats_9 if x[0] == rep]
            snd_scr, _, ev_scr = build_mode_sound(base, pool, seed(rep, KIND_2STEP_SCR, 4, 256), biome_w4, "West", "clued", n_lives=8, rounds=100)
            snd_cfm, _, ev_cfm = build_mode_sound(base, pool, seed(rep, KIND_2STEP_CFM, 4, 256), biome_w4, "West", "clued", n_lives=8, rounds=100)
            # Pond replay streams: exact training horizon (4 lives x 100 rounds per gen!)
            snd_p1, _, _ = build_mode_sound(base, pool, seed(rep, KIND_POND_STEP1, 4, 256), biome_w4, "West", "clued", n_lives=4, rounds=100)
            snd_p2, _, _ = build_mode_sound(base, pool, seed(rep, KIND_POND_STEP2, 4, 256), biome_w4, "West", "clued", n_lives=4, rounds=100)
            plan1 = make_plan_for_gen(seed(rep, KIND_POND_STEP1, 4, 256, extra=10))
            plan2 = make_plan_for_gen(seed(rep, KIND_POND_STEP2, 4, 256, extra=10))

            pops, _ = load(ROOT / f"r{rep}", 256)

            rep_agg = dict(
                seats=[],
                s2_repro_f1_tri=0, s2_repro_f12_tri=0, s2_cfm_pos_w4=0, s2_cfm_pos_w3=0,
                s2_best_cfm_w4=-9.0, s2_best_cfm_f1=0.0, s2_best_cfm_f12=0.0,
                lg_repro_f1_tri=0, lg_repro_f12_tri=0, lg_cfm_pos_w4=0, lg_cfm_pos_w3=0,
                lg_best_cfm_w4=-9.0, lg_best_cfm_f1=0.0, lg_best_cfm_f12=0.0,
                pond_natural_both_won=0, pond_paths_tested=0,
            )

            for _, arm, key, slot in rep_seats:
                s_tic = time.perf_counter()
                seat_tag = f"r{rep}_{key}_s{slot}"
                g_snap_8 = pops[key].genes.copy()
                parent = g_snap_8[slot - 1].copy()
                energy = RES[arm][4]  # 80 for Flat-80, 36 for Flat-36!

                rng = np.random.default_rng(seed(rep, KIND_2STEP_RNG, 4, 256, extra=slot))

                # 1) Step-1 screen
                s1_genes, s1_raw_deltas, s1_meta = generate_step1(parent, rng)
                s1_fire = forward_fire(s1_genes, snd_scr.latent, batch=32)
                s1_m4, s1_m3 = eval_w4_w3(s1_fire, ev_scr, biome_w4, biome_w3)
                intermediates, s1_bucket_counts = pick_intermediates(s1_m4)

                # 2) Step-2 endpoints + matched Large-Step 1-step endpoints
                s2_genes, s2_raw_deltas, s2_meta, lg_genes, lg_meta = generate_step2_and_matched_large(
                    parent, s1_genes, s1_meta, intermediates, rng
                )
                s2_fire = forward_fire(s2_genes, snd_scr.latent, batch=32)
                s2_m4, s2_m3 = eval_w4_w3(s2_fire, ev_scr, biome_w4, biome_w3)

                lg_fire = forward_fire(lg_genes, snd_scr.latent, batch=32)
                lg_m4, lg_m3 = eval_w4_w3(lg_fire, ev_scr, biome_w4, biome_w3)

                p_scr_w4 = float(s1_m4["solo_net"][0])
                p_scr_f1 = float(s1_m4["first_open_late_hit_rate"][0])
                p_scr_f12 = float(s1_m4["first_two_open_late_hit_rate"][0])
                p_scr_opl = float(s1_m4["opens_per_late"][0])

                # 3) Lock confirm candidates strictly from screen!
                s2_cids = select_confirm_subset(s2_m4, s2_m3, p_scr_w4, p_scr_f1, p_scr_f12, p_scr_opl)
                lg_cids = select_confirm_subset(lg_m4, lg_m3, p_scr_w4, p_scr_f1, p_scr_f12, p_scr_opl)

                # Evaluate [parent, 16 intermediates, s2_cids, lg_cids] together on untouched KIND_2STEP_CFM!
                inter_genes = np.stack([s1_genes[it["step1_idx"]] for it in intermediates], axis=0)
                eval_genes = np.concatenate([parent[None, :], inter_genes, s2_genes[s2_cids], lg_genes[lg_cids]], axis=0)
                fire_cfm = forward_fire(eval_genes, snd_cfm.latent, batch=32)
                bat_w4 = eval_cooldown_battery(fire_cfm, ev_cfm, biome_w4, cooldowns_ms=(480, 600, 720))
                bat_w3 = eval_cooldown_battery(fire_cfm, ev_cfm, biome_w3, cooldowns_ms=(600,))
                cfm4 = bat_w4["600"]
                cfm3 = bat_w3["600"]

                # Slice indices inside eval_genes
                off_inter = 1
                off_s2 = 1 + N_INTERMEDIATES
                off_lg = off_s2 + len(s2_cids)

                pc_net = float(cfm4["solo_net"][0])
                pc_f1 = float(cfm4["first_open_late_hit_rate"][0])
                pc_f12 = float(cfm4["first_two_open_late_hit_rate"][0])
                pc_opl = float(cfm4["opens_per_late"][0])

                def unpack_group(cids, scr4, off, metas, is_s2: bool):
                    repro_f1_tri, repro_f12_tri = [], []
                    pos_w4, pos_w3 = 0, 0
                    best_act_w4, best_f1, best_f12 = None, None, None
                    best_by_group = {"strict_up": None, "temp_dip": None}
                    for local_i, orig_i in enumerate(cids):
                        pos = off + local_i
                        # Screen vs confirm check
                        scr_f1_tri = (scr4["first_open_late_hit_rate"][orig_i] > p_scr_f1 + 1e-9) and (scr4["solo_net"][orig_i] > p_scr_w4 + 1e-9) and (scr4["opens_per_late"][orig_i] < p_scr_opl - 1e-9)
                        scr_f12_tri = (scr4["first_two_open_late_hit_rate"][orig_i] > p_scr_f12 + 1e-9) and (scr4["solo_net"][orig_i] > p_scr_w4 + 1e-9) and (scr4["opens_per_late"][orig_i] < p_scr_opl - 1e-9)

                        c_net = float(cfm4["solo_net"][pos])
                        c_f1 = float(cfm4["first_open_late_hit_rate"][pos])
                        c_f12 = float(cfm4["first_two_open_late_hit_rate"][pos])
                        c_opl = float(cfm4["opens_per_late"][pos])
                        c_lr = float(cfm4["late_recall"][pos])
                        c3_net = float(cfm3["solo_net"][pos])

                        cfm_f1_tri = (c_f1 > pc_f1 + 1e-9) and (c_net > pc_net + 1e-9) and (c_opl < pc_opl - 1e-9)
                        cfm_f12_tri = (c_f12 > pc_f12 + 1e-9) and (c_net > pc_net + 1e-9) and (c_opl < pc_opl - 1e-9)

                        rec = dict(
                            cand_id=int(orig_i),
                            meta=metas[orig_i],
                            cfm_W4_600=detailed_item(cfm4, pos),
                            cfm_W4_480=detailed_item(bat_w4["480"], pos),
                            cfm_W4_720=detailed_item(bat_w4["720"], pos),
                            cfm_W3_600=detailed_item(cfm3, pos),
                            repro_f1_tri=bool(scr_f1_tri and cfm_f1_tri),
                            repro_f12_tri=bool(scr_f12_tri and cfm_f12_tri),
                        )
                        if is_s2:
                            ms = metas[orig_i]["mid_slot"]
                            rec["mid_cfm_W4_600"] = detailed_item(cfm4, off_inter + ms)
                            grp = metas[orig_i]["group"]
                            if c_lr >= 0.20:
                                if best_by_group[grp] is None or c_net > best_by_group[grp]["cfm_W4_600"]["solo_net"]:
                                    best_by_group[grp] = rec
                        if scr_f1_tri and cfm_f1_tri:
                            repro_f1_tri.append(rec)
                        if scr_f12_tri and cfm_f12_tri:
                            repro_f12_tri.append(rec)
                        if c_net > 0.0:
                            pos_w4 += 1
                        if c3_net > 0.0:
                            pos_w3 += 1
                        if c_lr >= 0.20 and (best_act_w4 is None or c_net > best_act_w4["cfm_W4_600"]["solo_net"]):
                            best_act_w4 = rec
                        if best_f1 is None or (c_f1, c_net) > (best_f1["cfm_W4_600"]["first_open_late_hit_rate"], best_f1["cfm_W4_600"]["solo_net"]):
                            best_f1 = rec
                        if best_f12 is None or (c_f12, c_net) > (best_f12["cfm_W4_600"]["first_two_open_late_hit_rate"], best_f12["cfm_W4_600"]["solo_net"]):
                            best_f12 = rec
                    return dict(
                        tested_on_confirm=len(cids),
                        repro_f1_tri_count=len(repro_f1_tri),
                        repro_f12_tri_count=len(repro_f12_tri),
                        cfm_pos_w4=pos_w4,
                        cfm_pos_w3=pos_w3,
                        best_act_w4=best_act_w4,
                        best_f1=best_f1,
                        best_f12=best_f12,
                        best_by_group=best_by_group if is_s2 else None,
                        top_repro_f12=sorted(repro_f12_tri, key=lambda x: (-x["cfm_W4_600"]["solo_net"], -x["cfm_W4_600"]["first_two_open_late_hit_rate"]))[:3],
                    )

                s2_res = unpack_group(s2_cids, s2_m4, off_s2, s2_meta, is_s2=True)
                lg_res = unpack_group(lg_cids, lg_m4, off_lg, lg_meta, is_s2=False)

                # 4) Original Pond 2-Step Competitive Selection Replay (§51.1 #2) on top 3 Step-2 paths!
                pond_targets = []
                seen_cid = set()
                for label, rec in (
                    ("best_strict_up", s2_res["best_by_group"]["strict_up"]),
                    ("best_temp_dip", s2_res["best_by_group"]["temp_dip"]),
                    ("best_f12", s2_res["best_f12"]),
                ):
                    if rec is not None and rec["cand_id"] not in seen_cid:
                        pond_targets.append((label, rec))
                        seen_cid.add(rec["cand_id"])

                pond_replays = []
                for label, rec in pond_targets:
                    cid = rec["cand_id"]
                    m2 = s2_meta[cid]
                    s1_idx = m2["step1_idx"]
                    d1 = s1_raw_deltas[s1_idx]
                    sc1 = s1_meta[s1_idx]["scale"]
                    sgn1 = s1_meta[s1_idx]["sign"]
                    d2 = s2_raw_deltas[cid]
                    sc2 = m2["scale2"]
                    sgn2 = m2["sign2"]

                    r_s1 = replay_pond_step(g_snap_8, snd_p1, energy, plan1, slot - 1, d1, sc1, sgn1)
                    # Natural Step-2 if Step-1 won; otherwise counterfactual Step-2 forcing g_mid into target slot!
                    g_for_s2 = r_s1["next_genes"].copy()
                    natural_lineage = r_s1["target_won"]
                    if not natural_lineage:
                        g_for_s2[slot - 1] = s1_genes[s1_idx].copy()
                    r_s2 = replay_pond_step(g_for_s2, snd_p2, energy, plan2, slot - 1, d2, sc2, sgn2)

                    both_natural = bool(natural_lineage and r_s2["target_won"])
                    if both_natural:
                        rep_agg["pond_natural_both_won"] += 1
                    rep_agg["pond_paths_tested"] += 1

                    pr_entry = dict(
                        label=label,
                        cand_id=cid,
                        bucket=m2["bucket"],
                        step1_scale=sc1,
                        step2_scale=sc2,
                        energy=energy,
                        step1_delta_int=r_s1["target_minus_parent_int"],
                        step1_delta_net=r_s1["target_minus_parent_net"],
                        step1_won=r_s1["target_won"],
                        step1_winner_idx=r_s1["winner_idx"],
                        step2_mode="natural" if natural_lineage else "counterfactual_forced_mid",
                        step2_delta_int=r_s2["target_minus_parent_int"],
                        step2_delta_net=r_s2["target_minus_parent_net"],
                        step2_won=r_s2["target_won"],
                        step2_winner_idx=r_s2["winner_idx"],
                        natural_two_step_survived=both_natural,
                        cfm_W4_net=rec["cfm_W4_600"]["solo_net"],
                        cfm_W4_f1=rec["cfm_W4_600"]["first_open_late_hit_rate"],
                        cfm_W4_f12=rec["cfm_W4_600"]["first_two_open_late_hit_rate"],
                    )
                    pond_replays.append(pr_entry)
                    csv_pond_rows.append(dict(rep=rep, seat=seat_tag, **pr_entry))

                # L2 distance summaries (post-clip)
                s2_l2 = [m["l2_from_parent"] for m in s2_meta]
                lg_l2 = [m["l2_from_parent"] for m in lg_meta]

                out["seats"][seat_tag] = dict(
                    rep=rep, arm=arm, zone_key=key, slot=slot, energy=energy,
                    parent_cfm_W4_600=detailed_item(cfm4, 0),
                    parent_cfm_W4_480=detailed_item(bat_w4["480"], 0),
                    parent_cfm_W4_720=detailed_item(bat_w4["720"], 0),
                    parent_cfm_W3_600=detailed_item(cfm3, 0),
                    step1_bucket_counts=s1_bucket_counts,
                    intermediates=[
                        dict(inter, scale1=s1_meta[inter["step1_idx"]]["scale"],
                             scr_W4=detailed_item(s1_m4, inter["step1_idx"]),
                             cfm_W4=detailed_item(cfm4, off_inter + i))
                        for i, inter in enumerate(intermediates)
                    ],
                    l2_dist_summary=dict(
                        step2_median=round(float(np.median(s2_l2)), 4),
                        step2_mean=round(float(np.mean(s2_l2)), 4),
                        large_step_median=round(float(np.median(lg_l2)), 4),
                        large_step_mean=round(float(np.mean(lg_l2)), 4),
                    ),
                    step2=s2_res,
                    large_step=lg_res,
                    pond_replays=pond_replays,
                    seconds=round(time.perf_counter() - s_tic, 2),
                )

                # Accumulate rep summary
                rep_agg["seats"].append(seat_tag)
                rep_agg["s2_repro_f1_tri"] += s2_res["repro_f1_tri_count"]
                rep_agg["s2_repro_f12_tri"] += s2_res["repro_f12_tri_count"]
                rep_agg["s2_cfm_pos_w4"] += s2_res["cfm_pos_w4"]
                rep_agg["s2_cfm_pos_w3"] += s2_res["cfm_pos_w3"]
                if s2_res["best_act_w4"]:
                    rep_agg["s2_best_cfm_w4"] = max(rep_agg["s2_best_cfm_w4"], s2_res["best_act_w4"]["cfm_W4_600"]["solo_net"])
                if s2_res["best_f1"]:
                    rep_agg["s2_best_cfm_f1"] = max(rep_agg["s2_best_cfm_f1"], s2_res["best_f1"]["cfm_W4_600"]["first_open_late_hit_rate"])
                if s2_res["best_f12"]:
                    rep_agg["s2_best_cfm_f12"] = max(rep_agg["s2_best_cfm_f12"], s2_res["best_f12"]["cfm_W4_600"]["first_two_open_late_hit_rate"])

                rep_agg["lg_repro_f1_tri"] += lg_res["repro_f1_tri_count"]
                rep_agg["lg_repro_f12_tri"] += lg_res["repro_f12_tri_count"]
                rep_agg["lg_cfm_pos_w4"] += lg_res["cfm_pos_w4"]
                rep_agg["lg_cfm_pos_w3"] += lg_res["cfm_pos_w3"]
                if lg_res["best_act_w4"]:
                    rep_agg["lg_best_cfm_w4"] = max(rep_agg["lg_best_cfm_w4"], lg_res["best_act_w4"]["cfm_W4_600"]["solo_net"])
                if lg_res["best_f1"]:
                    rep_agg["lg_best_cfm_f1"] = max(rep_agg["lg_best_cfm_f1"], lg_res["best_f1"]["cfm_W4_600"]["first_open_late_hit_rate"])
                if lg_res["best_f12"]:
                    rep_agg["lg_best_cfm_f12"] = max(rep_agg["lg_best_cfm_f12"], lg_res["best_f12"]["cfm_W4_600"]["first_two_open_late_hit_rate"])

                b_s2 = s2_res["best_act_w4"]["cfm_W4_600"] if s2_res["best_act_w4"] else None
                b_lg = lg_res["best_act_w4"]["cfm_W4_600"] if lg_res["best_act_w4"] else None
                print(
                    f"{seat_tag:16} ({out['seats'][seat_tag]['seconds']:4.1f}s) "
                    f"S1(up={s1_bucket_counts['strict_up']},tie={s1_bucket_counts['exact_tie']},dip={s1_bucket_counts['temp_dip']}) | "
                    f"S2[rF1={s2_res['repro_f1_tri_count']},rF12={s2_res['repro_f12_tri_count']},posW4={s2_res['cfm_pos_w4']},bestW4={b_s2['solo_net'] if b_s2 else -9:+.3f}(f12={b_s2['first_two_open_late_hit_rate']*100 if b_s2 else 0:.1f}%,opL={b_s2['opens_per_late'] if b_s2 else 0:.2f})] | "
                    f"LG[rF1={lg_res['repro_f1_tri_count']},rF12={lg_res['repro_f12_tri_count']},posW4={lg_res['cfm_pos_w4']},bestW4={b_lg['solo_net'] if b_lg else -9:+.3f}] | "
                    f"L2(S2={np.median(s2_l2):.2f}/LG={np.median(lg_l2):.2f})",
                    flush=True,
                )

            out["by_rep"][str(rep)] = rep_agg

    out["seconds"] = round(time.perf_counter() - tic, 2)
    atomic_text(ROOT / "diagA_twostep.json", out)
    if csv_pond_rows:
        csv_path = ROOT / "diagA_pond_replays.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            wtr = csv.DictWriter(f, fieldnames=list(csv_pond_rows[0].keys()))
            wtr.writeheader()
            wtr.writerows(csv_pond_rows)
    print(f"\nDONE Part 2 Two-Step Scan & Pond Replay in {out['seconds']}s -> {ROOT / 'diagA_twostep.json'}", flush=True)


if __name__ == "__main__":
    main()
