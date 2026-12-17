"""Pilot 7B-2 Scheme 1: Frozen 1-step mutation scan on ALL 9 g=256 continuous-migration W4 Late seats.

Strictly follows GPT §48.3:
  - Includes all 9 g=256 continuous-migration W4 seats with confirm clued.late >= 0.40:
      r0: Flat-80_W4 seats 3, 4, 5, 7
      r1: Flat-36_W4 seats 3, 4, 8
      r2: Flat-36_W4 seats 4, 7
  - Exact original evolution mutation operator (sd=0.035, sd[208]=0.04, sd[209:273]=0.08,
    scales=(0.3, 1.0, 2.5) in antithetic pairs +-delta, clipped via pilot4.clip).
  - Fixed 1.84s Late delay, original READY=600ms cooldown, original West 6/24/70% prior.
  - Parent & 1,536 1-step mutants per seat (13,824 total) evaluated on the SAME new dev screen stream
    seed(rep, 20, 4, 256); parent + all interesting/top candidates independently confirmed on a
    SEPARATE new dev stream seed(rep, 21, 4, 256). Sealed graduation exam 610199 is NEVER touched.
  - Separates window vs price on the EXACT same binary action trajectory:
      W2_base (370ms, c=0.85), only_win_W3 (330ms, c=0.85), only_win_W4 (300ms, c=0.85),
      only_price_W3 (370ms, c=1.35), only_price_W4 (370ms, c=2.00),
      full_W3 (330ms, c=1.35), full_W4 (300ms, c=2.00).
  - Primary metrics: first_open_late_hit_rate (denom = ALL Late trials), opens_per_late, solo_net,
    plus late_recall, empty_false_open, survival (/8), third_open_hit_share, and b2b600_share.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import time
import numpy as np
from numba import njit, prange

from p3_core import accounts
from p6b_evolve import frozen, scores, load, clip, atomic_text
from p7b2_world import ARMS, BIOMES, seed
from p7b2_evolve import ROOT
from p7b2_exams import build_mode_sound
from pilot4 import w

SCALES = (0.3, 1.0, 2.5)
PAIRS_PER_SCALE = 256  # 256 pairs * 2 = 512 mutants/scale * 3 scales = 1,536 mutants/seat (13,824 total!)

REGIMES = (
    ("W2_base",       220, 590, 0.85),
    ("only_win_W3",   230, 560, 0.85),
    ("only_win_W4",   240, 540, 0.85),
    ("only_price_W3", 220, 590, 1.35),
    ("only_price_W4", 220, 590, 2.00),
    ("full_W3",       230, 560, 1.35),
    ("full_W4",       240, 540, 2.00),
)


@njit(parallel=True)
def eval_regime_with_order(fire, y, releases, warm, end, cost, frames, hop, ready):
    """Exact p3_core.accounts settlement + per-round open-order tracking (matching GPT §48.1).

    Returns (batch, lives, 14) int64:
      [0..8]: exact p3_core.accounts columns
      [9]:    late_opens_total (executed opens during y == 1 rounds)
      [10]:   late_hit_open1   (Late hits achieved by the 1st open of that round)
      [11]:   late_hit_open2   (Late hits achieved by the 2nd open of that round)
      [12]:   late_hit_open3   (Late hits achieved by the 3rd open of that round)
      [13]:   late_hit_open3_b2b600 (3rd-open Late hits where t2-t1==ready and t3-t2==ready)
    """
    batch, lives, _ = fire.shape
    out = np.zeros((batch, lives, 14), np.int64)
    for n in prange(batch):
        for l in range(lives):
            row = out[n, l]
            cash, last, death = 200000, -ready, -1
            for j in range(y.shape[1]):
                start = j * frames
                cash -= 10000
                if cash <= 0 and death < 0:
                    death = start * hop
                r = releases[l, j]
                arrival = start * hop + r
                before = row[3]
                yj = y[l, j]
                r_ord = 0
                t1, t2, t3 = -1, -1, -1
                for i in range(start, start + frames):
                    t = (i + 1) * hop
                    if r > 0 and arrival <= t:
                        if warm <= arrival - last <= end:
                            cash += 100000
                            row[4 + yj] += 1
                            if death < 0:
                                row[8] += 1
                            if yj == 1:
                                if r_ord == 1:
                                    row[10] += 1
                                elif r_ord == 2:
                                    row[11] += 1
                                elif r_ord == 3:
                                    row[12] += 1
                                    if (t2 - t1 == ready) and (t3 - t2 == ready):
                                        row[13] += 1
                        r = -1
                    if fire[n, l, i]:
                        row[2] += 1
                        if t - last >= ready:
                            last = t
                            row[3] += 1
                            r_ord += 1
                            if r_ord == 1:
                                t1 = t
                            elif r_ord == 2:
                                t2 = t
                            elif r_ord == 3:
                                t3 = t
                            cash -= cost
                            if death < 0:
                                row[7] += 1
                                if cash <= 0:
                                    death = t
                opens_this_round = row[3] - before
                if yj == 1:
                    row[9] += opens_this_round
                elif yj == 2 and opens_this_round > 0:
                    row[6] += 1
            row[0], row[1] = cash - 200000, death
    return out


def summarize_rows(rows_batch: np.ndarray, y: np.ndarray):
    """Vectorized summary metrics across (batch, lives, 14) -> dict of 1D arrays (batch,)."""
    rounds = y.shape[1]
    n_late = max(1, int((y == 1).sum()))
    n_early = max(1, int((y == 0).sum()))
    n_empty = max(1, int((y == 2).sum()))

    totals = rows_batch.sum(axis=1)  # (batch, 14)
    solo_net = rows_batch[:, :, 0].mean(axis=1) / (10000.0 * rounds)
    survival = (rows_batch[:, :, 1] < 0).sum(axis=1)
    early_rec = totals[:, 4] / float(n_early)
    late_rec = totals[:, 5] / float(n_late)
    empty_false = totals[:, 6] / float(n_empty)
    opens_per_life = rows_batch[:, :, 3].mean(axis=1)
    opens_per_late = totals[:, 9] / float(n_late)
    first_open_late = totals[:, 10] / float(n_late)
    second_open_late = totals[:, 11] / float(n_late)
    third_open_late = totals[:, 12] / float(n_late)
    third_share = np.where(totals[:, 5] > 0, totals[:, 12] / np.maximum(totals[:, 5], 1), 0.0)
    b2b600_of_third = np.where(totals[:, 12] > 0, totals[:, 13] / np.maximum(totals[:, 12], 1), 0.0)
    return dict(
        solo_net=solo_net,
        survival=survival,
        early_recall=early_rec,
        late_recall=late_rec,
        empty_false_open=empty_false,
        opens_per_life=opens_per_life,
        opens_per_late=opens_per_late,
        first_open_late_hit_rate=first_open_late,
        second_open_late_hit_rate=second_open_late,
        third_open_late_hit_rate=third_open_late,
        third_open_hit_share=third_share,
        b2b600_of_third_share=b2b600_of_third,
        late_hits=totals[:, 5],
        first_open_hits=totals[:, 10],
        third_open_hits=totals[:, 12],
    )


def row_dict(m: dict, idx: int):
    return dict(
        solo_net=round(float(m["solo_net"][idx]), 4),
        survival=int(m["survival"][idx]),
        late_recall=round(float(m["late_recall"][idx]), 4),
        early_recall=round(float(m["early_recall"][idx]), 4),
        empty_false_open=round(float(m["empty_false_open"][idx]), 4),
        opens_per_life=round(float(m["opens_per_life"][idx]), 2),
        opens_per_late=round(float(m["opens_per_late"][idx]), 3),
        first_open_late_hit_rate=round(float(m["first_open_late_hit_rate"][idx]), 4),
        second_open_late_hit_rate=round(float(m["second_open_late_hit_rate"][idx]), 4),
        third_open_late_hit_rate=round(float(m["third_open_late_hit_rate"][idx]), 4),
        third_open_hit_share=round(float(m["third_open_hit_share"][idx]), 4),
        b2b600_of_third_share=round(float(m["b2b600_of_third_share"][idx]), 4),
    )


def make_mutants(parent: np.ndarray, rep: int, slot: int):
    """Generate 1,536 1-step mutants using the EXACT p6b_evolve mutation operator (antithetic pairs)."""
    rng = np.random.default_rng(seed(rep, 22, 4, 256, extra=slot))
    sd = np.full(1089, 0.035, np.float32)
    sd[208] = 0.04
    sd[209:273] = 0.08
    muts = [parent[None, :].astype(np.float32)]
    meta = [dict(idx=0, is_parent=True, scale=0.0, sign=0, pair_id=-1)]
    mid = 1
    for sc in SCALES:
        raw = rng.standard_normal((PAIRS_PER_SCALE, 1089)).astype(np.float32)
        d = raw * sd * np.float32(sc)
        pos = clip(parent[None, :] + d)
        neg = clip(parent[None, :] - d)
        # Interleave +delta, -delta
        stacked = np.stack((pos, neg), axis=1).reshape(2 * PAIRS_PER_SCALE, 1089)
        muts.append(stacked)
        for p in range(PAIRS_PER_SCALE):
            meta.append(dict(idx=mid, is_parent=False, scale=sc, sign=+1, pair_id=p))
            mid += 1
            meta.append(dict(idx=mid, is_parent=False, scale=sc, sign=-1, pair_id=p))
            mid += 1
    return np.concatenate(muts, axis=0), meta


def forward_req(genes: np.ndarray, latent, batch: int = 32):
    parts = []
    for i in range(0, len(genes), batch):
        parts.append((scores(genes[i:i + batch], latent) > 0).cpu().numpy())
    return np.concatenate(parts, axis=0)


def eval_all_regimes(req: np.ndarray, snd):
    res = {}
    for name, warm_ms, end_ms, cost in REGIMES:
        rows = eval_regime_with_order(
            req, snd.outcomes, snd.releases,
            warm_ms * w.MS, end_ms * w.MS, int(round(cost * 10000)),
            160, w.HOP, w.READY,
        )
        res[name] = (rows, summarize_rows(rows, snd.outcomes))
    return res


def discover_nine_seats():
    """Verify and return the EXACT 9 continuous-migration W4 seats with confirm clued.late >= 0.40."""
    found = []
    for rep in (0, 1, 2):
        cf = json.loads((ROOT / f"r{rep}" / "exam_confirm.json").read_text(encoding="utf-8"))
        for arm in ARMS:
            k = f"{arm}_W4"
            for s in cf["zones"][k]["seats"]:
                if s["clued"]["late"] >= 0.40:
                    found.append((rep, arm, k, int(s["slot"])))
    expected = [
        (0, "Flat-80", "Flat-80_W4", 3),
        (0, "Flat-80", "Flat-80_W4", 4),
        (0, "Flat-80", "Flat-80_W4", 5),
        (0, "Flat-80", "Flat-80_W4", 7),
        (1, "Flat-36", "Flat-36_W4", 3),
        (1, "Flat-36", "Flat-36_W4", 4),
        (1, "Flat-36", "Flat-36_W4", 8),
        (2, "Flat-36", "Flat-36_W4", 4),
        (2, "Flat-36", "Flat-36_W4", 7),
    ]
    assert found == expected, f"Seat list mismatch: {found} != {expected}"
    return found


def main():
    tic = time.perf_counter()
    seats_9 = discover_nine_seats()
    print(f"Verified exact 9 target W4 Late seats (mutants/seat={3*2*PAIRS_PER_SCALE}, total={9*3*2*PAIRS_PER_SCALE})", flush=True)
    base, _ = frozen()

    out = {
        "config": dict(
            scales=list(SCALES),
            pairs_per_scale=PAIRS_PER_SCALE,
            mutants_per_seat=3 * 2 * PAIRS_PER_SCALE,
            total_mutants=9 * 3 * 2 * PAIRS_PER_SCALE,
            lives=8,
            rounds=100,
            prior_west=[0.06, 0.24, 0.70],
            ready_ms=int(w.READY // w.MS),
            late_s=1.84,
            regimes=[dict(name=n, warm_ms=wm, end_ms=em, cost=c) for n, wm, em, c in REGIMES],
            note="Screen uses seed(rep,20,4,256); confirm uses seed(rep,21,4,256); RNG uses seed(rep,22,4,256,slot). Sealed 610199 untouched.",
        ),
        "by_rep": {},
        "seats": {},
    }
    csv_candidates = []

    with ThreadPoolExecutor(4) as pool:
        for rep in (0, 1, 2):
            rep_seats = [x for x in seats_9 if x[0] == rep]
            biome_w4 = BIOMES["Flat-80"][4]  # Identical W4 physics across all 3 arms!
            snd_scr, _, _ = build_mode_sound(base, pool, seed(rep, 20, 4, 256), biome_w4, "West", "clued", n_lives=8, rounds=100)
            snd_cfm, _, _ = build_mode_sound(base, pool, seed(rep, 21, 4, 256), biome_w4, "West", "clued", n_lives=8, rounds=100)
            pops, _ = load(ROOT / f"r{rep}", 256)

            rep_summary = dict(
                seats=[],
                n_mutants_scanned=0,
                # Screen counts across all seats in this rep
                scr_w4_net_gt_parent=0,
                scr_w4_net_gt_zero=0,
                scr_w4_first_open_gt_parent=0,
                scr_w4_triple_improve=0,      # d_first > 0 & d_net > 0 & d_op_late < 0
                scr_w4_triple_improve_ge5pp=0,# d_first >= 0.05 & d_net > 0 & d_op_late < 0
                scr_w3_triple_improve=0,
                # Confirm counts (reproducible on independent dev stream!)
                cfm_candidates_tested=0,
                cfm_w4_triple_improve=0,
                cfm_w4_triple_improve_ge5pp=0,
                cfm_w4_net_gt_zero=0,
                cfm_w4_best_net=-9.0,
                cfm_w4_best_first_open=0.0,
                cfm_w3_triple_improve=0,
                cfm_w3_net_gt_zero=0,
                cfm_w3_best_net=-9.0,
            )

            for _, arm, key, slot in rep_seats:
                s_tic = time.perf_counter()
                parent = pops[key].genes[slot - 1]
                genes, meta = make_mutants(parent, rep, slot)
                req_scr = forward_req(genes, snd_scr.latent, batch=32)

                # Cross-check exact bit-for-bit equality with p3_core.accounts on parent across W2, W3, W4!
                reg_scr = eval_all_regimes(req_scr, snd_scr)
                for rname, wm, em, c in (("W2_base", 220, 590, 0.85), ("full_W3", 230, 560, 1.35), ("full_W4", 240, 540, 2.00)):
                    ref_acc = accounts(req_scr[:1], snd_scr.outcomes, snd_scr.releases, wm * w.MS, em * w.MS, int(round(c * 10000)), 160, w.HOP, w.READY)
                    np.testing.assert_array_equal(reg_scr[rname][0][:1, :, :9], ref_acc)

                # Extract screen stats for mutants (indices 1..M) vs parent (index 0)
                w4_s = reg_scr["full_W4"][1]
                w3_s = reg_scr["full_W3"][1]
                p_w4_net = w4_s["solo_net"][0]
                p_w4_f1 = w4_s["first_open_late_hit_rate"][0]
                p_w4_opl = w4_s["opens_per_late"][0]
                p_w3_net = w3_s["solo_net"][0]
                p_w3_f1 = w3_s["first_open_late_hit_rate"][0]
                p_w3_opl = w3_s["opens_per_late"][0]

                m_slice = slice(1, len(genes))
                w4_net_up = w4_s["solo_net"][m_slice] > p_w4_net + 1e-9
                w4_net_pos = w4_s["solo_net"][m_slice] > 0.0
                w4_f1_up = w4_s["first_open_late_hit_rate"][m_slice] > p_w4_f1 + 1e-9
                w4_opl_dn = w4_s["opens_per_late"][m_slice] < p_w4_opl - 1e-9
                w4_triple = w4_f1_up & w4_net_up & w4_opl_dn
                w4_triple_5pp = (w4_s["first_open_late_hit_rate"][m_slice] >= p_w4_f1 + 0.05) & w4_net_up & w4_opl_dn

                w3_net_up = w3_s["solo_net"][m_slice] > p_w3_net + 1e-9
                w3_f1_up = w3_s["first_open_late_hit_rate"][m_slice] > p_w3_f1 + 1e-9
                w3_opl_dn = w3_s["opens_per_late"][m_slice] < p_w3_opl - 1e-9
                w3_triple = w3_f1_up & w3_net_up & w3_opl_dn

                # Breakdown by mutation step-size tier (0.3, 1.0, 2.5)
                scales_arr = np.array([m["scale"] for m in meta[1:]])
                by_tier = {}
                for sc in SCALES:
                    mask = scales_arr == sc
                    idx_tier = np.flatnonzero(mask) + 1
                    # Fewer-opens-fewer-hits check: among mutants with opens_per_late < parent - 0.3, median delta_late_recall
                    less_op = idx_tier[w4_s["opens_per_late"][idx_tier] < p_w4_opl - 0.3]
                    by_tier[str(sc)] = dict(
                        n=int(mask.sum()),
                        w4_net_gt_parent=int(w4_net_up[mask].sum()),
                        w4_triple=int(w4_triple[mask].sum()),
                        w4_triple_5pp=int(w4_triple_5pp[mask].sum()),
                        w4_max_net=round(float(w4_s["solo_net"][idx_tier].max()), 4),
                        w4_max_first_open=round(float(w4_s["first_open_late_hit_rate"][idx_tier].max()), 4),
                        w3_max_net=round(float(w3_s["solo_net"][idx_tier].max()), 4),
                        n_less_op_03=int(len(less_op)),
                        med_delta_late_if_less_op=round(float(np.median(w4_s["late_recall"][less_op] - w4_s["late_recall"][0])), 4) if len(less_op) else None,
                        med_delta_f1_if_less_op=round(float(np.median(w4_s["first_open_late_hit_rate"][less_op] - p_w4_f1)), 4) if len(less_op) else None,
                    )

                # Select generous candidate set for independent confirm re-evaluation
                cand_set = {0}
                # 1) All screen W4 or W3 triple-improvers
                for idx in np.flatnonzero(w4_triple | w3_triple) + 1:
                    cand_set.add(int(idx))
                # 2) All mutants with W4 first_open >= 0.03 or W4 net > -0.60 or W3 net > 0.0
                for idx in np.flatnonzero(
                    (w4_s["first_open_late_hit_rate"][m_slice] >= 0.03)
                    | (w4_s["solo_net"][m_slice] > -0.60)
                    | (w3_s["solo_net"][m_slice] > 0.0)
                ) + 1:
                    cand_set.add(int(idx))
                # 3) Top 16 by W4 net (with late_recall >= 0.20), Top 16 by W4 first_open, Top 16 by W3 net (with late_recall >= 0.20)
                act_w4 = np.flatnonzero(w4_s["late_recall"][m_slice] >= 0.20) + 1
                if len(act_w4):
                    for idx in act_w4[np.argsort(-w4_s["solo_net"][act_w4])[:16]]:
                        cand_set.add(int(idx))
                for idx in (np.argsort(-w4_s["first_open_late_hit_rate"][m_slice])[:16] + 1):
                    cand_set.add(int(idx))
                act_w3 = np.flatnonzero(w3_s["late_recall"][m_slice] >= 0.20) + 1
                if len(act_w3):
                    for idx in act_w3[np.argsort(-w3_s["solo_net"][act_w3])[:16]]:
                        cand_set.add(int(idx))
                # 4) Also top 8 overall by W4 net regardless of late_recall (to see if silence/early dominates)
                for idx in (np.argsort(-w4_s["solo_net"][m_slice])[:8] + 1):
                    cand_set.add(int(idx))

                cand_ids = sorted(cand_set)
                cand_genes = genes[cand_ids]
                req_cfm = forward_req(cand_genes, snd_cfm.latent, batch=32)
                reg_cfm = eval_all_regimes(req_cfm, snd_cfm)

                # Confirm metrics (parent is position 0 in cand_ids!)
                assert cand_ids[0] == 0
                w4_c = reg_cfm["full_W4"][1]
                w3_c = reg_cfm["full_W3"][1]
                pc_w4_net = w4_c["solo_net"][0]
                pc_w4_f1 = w4_c["first_open_late_hit_rate"][0]
                pc_w4_opl = w4_c["opens_per_late"][0]
                pc_w3_net = w3_c["solo_net"][0]
                pc_w3_f1 = w3_c["first_open_late_hit_rate"][0]
                pc_w3_opl = w3_c["opens_per_late"][0]

                confirmed_w4_triple = []
                confirmed_w4_triple_5pp = []
                confirmed_w3_triple = []
                best_cfm_w4_active = None
                best_cfm_w4_f1 = None
                best_cfm_w3_active = None

                for pos, orig_idx in enumerate(cand_ids):
                    if pos == 0:
                        continue
                    c_w4_net = float(w4_c["solo_net"][pos])
                    c_w4_f1 = float(w4_c["first_open_late_hit_rate"][pos])
                    c_w4_opl = float(w4_c["opens_per_late"][pos])
                    c_w4_lr = float(w4_c["late_recall"][pos])
                    c_w3_net = float(w3_c["solo_net"][pos])
                    c_w3_f1 = float(w3_c["first_open_late_hit_rate"][pos])
                    c_w3_opl = float(w3_c["opens_per_late"][pos])
                    c_w3_lr = float(w3_c["late_recall"][pos])

                    # Reproducible triple improvement: BOTH on screen AND on confirm!
                    is_scr_w4_tri = bool(w4_triple[orig_idx - 1])
                    is_cfm_w4_tri = (c_w4_f1 > pc_w4_f1 + 1e-9) and (c_w4_net > pc_w4_net + 1e-9) and (c_w4_opl < pc_w4_opl - 1e-9)
                    is_cfm_w4_tri5 = (c_w4_f1 >= pc_w4_f1 + 0.05) and (c_w4_net > pc_w4_net + 1e-9) and (c_w4_opl < pc_w4_opl - 1e-9)
                    is_scr_w3_tri = bool(w3_triple[orig_idx - 1])
                    is_cfm_w3_tri = (c_w3_f1 > pc_w3_f1 + 1e-9) and (c_w3_net > pc_w3_net + 1e-9) and (c_w3_opl < pc_w3_opl - 1e-9)

                    rec_cand = dict(
                        mutant_idx=orig_idx,
                        scale=meta[orig_idx]["scale"],
                        sign=meta[orig_idx]["sign"],
                        scr_W4=row_dict(w4_s, orig_idx),
                        cfm_W4=row_dict(w4_c, pos),
                        scr_W3=row_dict(w3_s, orig_idx),
                        cfm_W3=row_dict(w3_c, pos),
                        cfm_regimes={rname: row_dict(reg_cfm[rname][1], pos) for rname, *_ in REGIMES},
                        repro_w4_triple=bool(is_scr_w4_tri and is_cfm_w4_tri),
                        repro_w4_triple_5pp=bool(w4_triple_5pp[orig_idx - 1] and is_cfm_w4_tri5),
                        repro_w3_triple=bool(is_scr_w3_tri and is_cfm_w3_tri),
                    )
                    if is_scr_w4_tri and is_cfm_w4_tri:
                        confirmed_w4_triple.append(rec_cand)
                    if w4_triple_5pp[orig_idx - 1] and is_cfm_w4_tri5:
                        confirmed_w4_triple_5pp.append(rec_cand)
                    if is_scr_w3_tri and is_cfm_w3_tri:
                        confirmed_w3_triple.append(rec_cand)
                    if c_w4_lr >= 0.20:
                        if best_cfm_w4_active is None or c_w4_net > best_cfm_w4_active["cfm_W4"]["solo_net"]:
                            best_cfm_w4_active = rec_cand
                    if best_cfm_w4_f1 is None or (c_w4_f1, c_w4_net) > (best_cfm_w4_f1["cfm_W4"]["first_open_late_hit_rate"], best_cfm_w4_f1["cfm_W4"]["solo_net"]):
                        best_cfm_w4_f1 = rec_cand
                    if c_w3_lr >= 0.20:
                        if best_cfm_w3_active is None or c_w3_net > best_cfm_w3_active["cfm_W3"]["solo_net"]:
                            best_cfm_w3_active = rec_cand

                    if (is_scr_w4_tri and is_cfm_w4_tri) or (is_scr_w3_tri and is_cfm_w3_tri) or c_w4_f1 >= 0.03 or c_w4_net > -0.60 or c_w3_net > 0.0:
                        csv_candidates.append(dict(
                            rep=rep, seat=f"{key}_s{slot}", mutant_idx=orig_idx, scale=meta[orig_idx]["scale"],
                            repro_w4_tri=int(is_scr_w4_tri and is_cfm_w4_tri),
                            repro_w3_tri=int(is_scr_w3_tri and is_cfm_w3_tri),
                            p_cfm_w4_net=round(float(pc_w4_net), 4), c_cfm_w4_net=round(c_w4_net, 4),
                            p_cfm_w4_f1=round(float(pc_w4_f1), 4), c_cfm_w4_f1=round(c_w4_f1, 4),
                            p_cfm_w4_opl=round(float(pc_w4_opl), 3), c_cfm_w4_opl=round(c_w4_opl, 3),
                            c_cfm_w4_lr=round(c_w4_lr, 4), c_cfm_w4_false=round(float(w4_c["empty_false_open"][pos]), 4),
                            c_cfm_w4_surv=int(w4_c["survival"][pos]), c_cfm_w4_3rd_sh=round(float(w4_c["third_open_hit_share"][pos]), 4),
                            p_cfm_w3_net=round(float(pc_w3_net), 4), c_cfm_w3_net=round(c_w3_net, 4),
                            c_cfm_w3_f1=round(c_w3_f1, 4), c_cfm_w3_lr=round(c_w3_lr, 4), c_cfm_w3_surv=int(w3_c["survival"][pos]),
                        ))

                seat_tag = f"r{rep}_{key}_s{slot}"
                seat_doc = dict(
                    rep=rep, arm=arm, zone_key=key, slot=slot,
                    parent_screen={rname: row_dict(reg_scr[rname][1], 0) for rname, *_ in REGIMES},
                    parent_confirm={rname: row_dict(reg_cfm[rname][1], 0) for rname, *_ in REGIMES},
                    screen_counts=dict(
                        n_mutants=len(genes) - 1,
                        w4_net_gt_parent=int(w4_net_up.sum()),
                        w4_net_gt_zero=int(w4_net_pos.sum()),
                        w4_first_open_gt_parent=int(w4_f1_up.sum()),
                        w4_triple_improve=int(w4_triple.sum()),
                        w4_triple_improve_5pp=int(w4_triple_5pp.sum()),
                        w3_triple_improve=int(w3_triple.sum()),
                        w3_net_gt_zero=int((w3_s["solo_net"][m_slice] > 0.0).sum()),
                    ),
                    by_tier=by_tier,
                    confirm_counts=dict(
                        candidates_tested=len(cand_ids) - 1,
                        repro_w4_triple=len(confirmed_w4_triple),
                        repro_w4_triple_5pp=len(confirmed_w4_triple_5pp),
                        repro_w3_triple=len(confirmed_w3_triple),
                        cfm_w4_net_gt_zero=int((w4_c["solo_net"][1:] > 0.0).sum()),
                        cfm_w3_net_gt_zero=int((w3_c["solo_net"][1:] > 0.0).sum()),
                    ),
                    best_cfm_w4_active=best_cfm_w4_active,
                    best_cfm_w4_f1=best_cfm_w4_f1,
                    best_cfm_w3_active=best_cfm_w3_active,
                    top_repro_w4_triple=sorted(confirmed_w4_triple, key=lambda x: (-x["cfm_W4"]["first_open_late_hit_rate"], -x["cfm_W4"]["solo_net"]))[:5],
                    seconds=round(time.perf_counter() - s_tic, 2),
                )
                out["seats"][seat_tag] = seat_doc

                # Accumulate rep summary
                rep_summary["seats"].append(seat_tag)
                rep_summary["n_mutants_scanned"] += len(genes) - 1
                rep_summary["scr_w4_net_gt_parent"] += int(w4_net_up.sum())
                rep_summary["scr_w4_net_gt_zero"] += int(w4_net_pos.sum())
                rep_summary["scr_w4_first_open_gt_parent"] += int(w4_f1_up.sum())
                rep_summary["scr_w4_triple_improve"] += int(w4_triple.sum())
                rep_summary["scr_w4_triple_improve_ge5pp"] += int(w4_triple_5pp.sum())
                rep_summary["scr_w3_triple_improve"] += int(w3_triple.sum())
                rep_summary["cfm_candidates_tested"] += len(cand_ids) - 1
                rep_summary["cfm_w4_triple_improve"] += len(confirmed_w4_triple)
                rep_summary["cfm_w4_triple_improve_ge5pp"] += len(confirmed_w4_triple_5pp)
                rep_summary["cfm_w4_net_gt_zero"] += int((w4_c["solo_net"][1:] > 0.0).sum())
                rep_summary["cfm_w3_triple_improve"] += len(confirmed_w3_triple)
                rep_summary["cfm_w3_net_gt_zero"] += int((w3_c["solo_net"][1:] > 0.0).sum())
                if best_cfm_w4_active is not None:
                    rep_summary["cfm_w4_best_net"] = max(rep_summary["cfm_w4_best_net"], best_cfm_w4_active["cfm_W4"]["solo_net"])
                if best_cfm_w4_f1 is not None:
                    rep_summary["cfm_w4_best_first_open"] = max(rep_summary["cfm_w4_best_first_open"], best_cfm_w4_f1["cfm_W4"]["first_open_late_hit_rate"])
                if best_cfm_w3_active is not None:
                    rep_summary["cfm_w3_best_net"] = max(rep_summary["cfm_w3_best_net"], best_cfm_w3_active["cfm_W3"]["solo_net"])

                print(
                    f"{seat_tag:16} ({seat_doc['seconds']:4.1f}s) "
                    f"P_cfm[W4={pc_w4_net:+.3f},f1={pc_w4_f1*100:.1f}%,opL={pc_w4_opl:.2f},L={w4_c['late_recall'][0]*100:.1f}%,3rd={w4_c['third_open_hit_share'][0]*100:.1f}%] | "
                    f"scr_tri={int(w4_triple.sum())}(>=5pp:{int(w4_triple_5pp.sum())}) "
                    f"repro_tri={len(confirmed_w4_triple)}(>=5pp:{len(confirmed_w4_triple_5pp)}) | "
                    f"best_cfm_f1={best_cfm_w4_f1['cfm_W4']['first_open_late_hit_rate']*100:.1f}%(W4={best_cfm_w4_f1['cfm_W4']['solo_net']:+.3f},opL={best_cfm_w4_f1['cfm_W4']['opens_per_late']:.2f}) | "
                    f"best_cfm_W3={best_cfm_w3_active['cfm_W3']['solo_net'] if best_cfm_w3_active else -9:+.3f}",
                    flush=True,
                )

            out["by_rep"][str(rep)] = rep_summary

    out["seconds"] = round(time.perf_counter() - tic, 2)
    atomic_text(ROOT / "step1_scan.json", out)
    if csv_candidates:
        csv_path = ROOT / "step1_scan_candidates.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            wtr = csv.DictWriter(f, fieldnames=list(csv_candidates[0].keys()))
            wtr.writeheader()
            wtr.writerows(csv_candidates)
    print(f"\nDONE Pilot 7B-2 Scheme-1 frozen 1-step scan in {out['seconds']}s -> {ROOT / 'step1_scan.json'}", flush=True)
    for rep in ("0", "1", "2"):
        rs = out["by_rep"][rep]
        print(
            f"  REP {rep} ({len(rs['seats'])} seats, {rs['n_mutants_scanned']} muts): "
            f"W4 repro_tri={rs['cfm_w4_triple_improve']}(>=5pp:{rs['cfm_w4_triple_improve_ge5pp']}), "
            f"W4_pos={rs['cfm_w4_net_gt_zero']}, best_f1={rs['cfm_w4_best_first_open']*100:.1f}%, best_W4={rs['cfm_w4_best_net']:+.3f} | "
            f"W3 repro_tri={rs['cfm_w3_triple_improve']}, W3_pos={rs['cfm_w3_net_gt_zero']}, best_W3={rs['cfm_w3_best_net']:+.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
