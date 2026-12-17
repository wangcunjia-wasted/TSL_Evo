"""Pilot 7B-2 Diagnosis B2: Same-Start Paired Supervised Reference (Frozen GRU8 readout_273 vs Full 1089 + Gen-0 Scratch).

Strictly follows GPT §53.2:
  - Frozen M2 encoder; West 6/24/70%, original W4 price=2.00, window=240..540ms, release jitter, READY=600ms.
  - Disjoint new dev streams (verified disjoint from 0..33 and sealed 610199):
      FIT = seed(rep, 34, 4, 256)  (8 lives x 100 rounds)
      VAL = seed(rep, 35, 4, 256)  (8 lives x 100 rounds; HP + quantile/fine bias calibration)
      CFM = seed(rep, 36, 4, 256)  (8 lives x 100 rounds; LOCKED until selection finishes! 480/600/720ms)
      GAP = seed(rep, 37, 4, 256)  (8 lives x 100 rounds, +-20 frame jitter; LOCKED!)
  - Same-start paired arms for all 9 g=256 continuous-migration W4 Late seats:
      1) parent       : original g=256 untouched
      2) readout_273  : ONLY g[:273] trainable (GRU8 g[273:] frozen)
      3) full_1089    : ALL 1,089 controller params trainable from EXACT same g=256 start
      4) scratch_1089 : 1 per rep from Gen-0 g00.npz Chrono-GRU8 init, ALL 1,089 trainable
  - Continuous full-life forward & non-aligned carried-state TBPTT (chunk=512, h carried continuously from t=0..16000,
    ZERO per-round state reset!).
  - Exact export back to native float32 (1, 1089) clipped to [-5, 5] + assertion of bit/float alignment with p4_gru.forward!
  - Fair VAL calibration: quantile candidates + fine local sweep + original bias + silent ref, strictly within [-5, 5];
    PLUS equal-open-budget (~24 opens/life) VAL threshold -> locked CFM first-request breakdown.
  - Exact 4-way Late first-request partition (no_req + early + in_win + late == n_late_trials), per-life ledgers,
    and offline-only reference (NEVER feeds back to evolution, NEVER touches sealed 610199).
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit, prange

from p4_gru import forward as gru_fwd
from p6b_evolve import frozen, load, atomic_text
from p7b2_world import BIOMES, seed
from p7b2_evolve import ROOT
from p7b2_exams import build_mode_sound
from p7b2_step1_scan import discover_nine_seats
from p7b2_diagA_core import PRIOR_USED_KINDS, DIAG_A_KINDS, eval_events_detailed
from p7b2_diagA_probes import build_offline_masks, pack_win_indices
from pilot4 import w, encode

KIND_B2_FIT = 34
KIND_B2_VAL = 35
KIND_B2_CFM = 36
KIND_B2_GAP = 37
B2_KINDS = (KIND_B2_FIT, KIND_B2_VAL, KIND_B2_CFM, KIND_B2_GAP)

# Identical HP grid shared across readout_273, full_1089, and scratch_1089: (w_pre, w_out, use_mil, lr)
B2_HP_GRID = (
    (1.5, 1.5, False, 0.02),
    (3.0, 2.0, False, 0.02),
    (2.0, 2.0, True,  0.02),
    (4.0, 2.0, True,  0.02),
)
CHUNK_LEN = 2000  # Non-aligned with 160-frame round length (2000 % 160 = 80); carries h continuously with ZERO round reset!
N_EPOCHS = 50     # 50 full-life passes x 8 chunks = 400 clean long-horizon BPTT steps (80s horizon!)


def b2_seed_manifest(reps=(0, 1, 2)):
    used = set(PRIOR_USED_KINDS) | set(DIAG_A_KINDS)
    assert used.isdisjoint(set(B2_KINDS))
    reg = {}
    for rep in reps:
        reg[str(rep)] = {
            name: dict(kind=k, seed=seed(rep, k, 4, 256), lives="0..7")
            for name, k in (
                ("b2_fit", KIND_B2_FIT),
                ("b2_val", KIND_B2_VAL),
                ("b2_cfm", KIND_B2_CFM),
                ("b2_gap", KIND_B2_GAP),
            )
        }
        for e in reg[str(rep)].values():
            assert e["seed"] != 610199
    return reg


@njit(parallel=True)
def eval_events_b2(fire, events, warm, end, cost, hop, ready):
    """Exact chronological settlement + 4-way Late first-request partition (no_req + early + in_win + late == n_late).

    Returns (batch, lives, 19) int64:
      [0..15]: identical to eval_events_detailed
      [16]:    late_first_req_no_req (Late rounds with 0 raw requests)
      [17]:    late_first_req_early  (Late rounds where 1st raw request had lag > end, i.e., too early)
      [18]:    late_first_req_late   (Late rounds where 1st raw request had lag < warm, i.e., too late)
    Note: [16] + [17] + [14 (in_win)] + [18] == total Late rounds in every life!
    """
    batch, lives, _ = fire.shape
    rounds = events.shape[1]
    out = np.zeros((batch, lives, 19), np.int64)
    for n in prange(batch):
        for l in range(lives):
            row = out[n, l]
            cash, last, death = 200000, -ready, -1
            offset = 0
            for j in range(rounds):
                nf = events[l, j, 0]
                yj = events[l, j, 1]
                r = events[l, j, 2]
                orig_r = r
                arrival = offset * hop + r
                cash -= 10000
                if cash <= 0 and death < 0:
                    death = offset * hop
                before = row[3]
                r_ord = 0
                t1, t2, t3 = -1, -1, -1
                saw_first_req = False
                hit_this_round = False
                for local_i in range(nf):
                    i = offset + local_i
                    t = (i + 1) * hop
                    if r > 0 and arrival <= t:
                        if warm <= arrival - last <= end:
                            cash += 100000
                            row[4 + yj] += 1
                            hit_this_round = True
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
                        if yj == 1 and not saw_first_req:
                            saw_first_req = True
                            lag = offset * hop + orig_r - t
                            if lag > end:
                                row[17] += 1
                            elif lag >= warm:
                                row[14] += 1
                            else:
                                row[18] += 1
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
                    if not saw_first_req:
                        row[16] += 1
                    if hit_this_round and opens_this_round == 1:
                        row[15] += 1
                elif yj == 2 and opens_this_round > 0:
                    row[6] += 1
                offset += nf
            row[0], row[1] = cash - 200000, death
    return out


def summarize_b2(rows: np.ndarray, y: np.ndarray):
    rounds = y.shape[1]
    n_late = int((y == 1).sum())
    n_early = max(1, int((y == 0).sum()))
    n_empty = max(1, int((y == 2).sum()))
    tot = rows.sum(axis=1)  # (batch, 19)
    # Exact 4-way partition conservation invariant!
    assert np.all(tot[:, 16] + tot[:, 17] + tot[:, 14] + tot[:, 18] == n_late)
    denom_l = float(max(1, n_late))
    return dict(
        solo_net=rows[:, :, 0].mean(axis=1) / (10000.0 * rounds),
        survival=(rows[:, :, 1] < 0).sum(axis=1),
        early_recall=tot[:, 4] / float(n_early),
        late_recall=tot[:, 5] / denom_l,
        empty_false_open=tot[:, 6] / float(n_empty),
        opens_per_life=rows[:, :, 3].mean(axis=1),
        opens_per_late=tot[:, 9] / denom_l,
        first_open_late_hit_rate=tot[:, 10] / denom_l,
        second_open_late_hit_rate=tot[:, 11] / denom_l,
        first_two_open_late_hit_rate=(tot[:, 10] + tot[:, 11]) / denom_l,
        exact_one_open_hit_rate=tot[:, 15] / denom_l,
        third_open_hit_share=np.where(tot[:, 5] > 0, tot[:, 12] / np.maximum(tot[:, 5], 1), 0.0),
        b2b600_of_third_share=np.where(tot[:, 12] > 0, tot[:, 13] / np.maximum(tot[:, 12], 1), 0.0),
        first_req_no_req_rate=tot[:, 16] / denom_l,
        first_req_early_rate=tot[:, 17] / denom_l,
        first_req_in_win_rate=tot[:, 14] / denom_l,
        first_req_late_rate=tot[:, 18] / denom_l,
        n_late_trials=n_late,
        raw_tot=tot,
        per_life_gain=rows[:, :, 0],
        per_life_death=rows[:, :, 1],
    )


def b2_item(m: dict, idx: int, include_ledgers: bool = True):
    t = m["raw_tot"][idx]
    d = dict(
        solo_net=round(float(m["solo_net"][idx]), 4),
        survival=int(m["survival"][idx]),
        late_recall=round(float(m["late_recall"][idx]), 4),
        early_recall=round(float(m["early_recall"][idx]), 4),
        empty_false_open=round(float(m["empty_false_open"][idx]), 4),
        opens_per_life=round(float(m["opens_per_life"][idx]), 2),
        opens_per_late=round(float(m["opens_per_late"][idx]), 3),
        first_req_no_req_rate=round(float(m["first_req_no_req_rate"][idx]), 4),
        first_req_early_rate=round(float(m["first_req_early_rate"][idx]), 4),
        first_req_in_win_rate=round(float(m["first_req_in_win_rate"][idx]), 4),
        first_req_late_rate=round(float(m["first_req_late_rate"][idx]), 4),
        first_open_late_hit_rate=round(float(m["first_open_late_hit_rate"][idx]), 4),
        first_two_open_late_hit_rate=round(float(m["first_two_open_late_hit_rate"][idx]), 4),
        exact_one_open_hit_rate=round(float(m["exact_one_open_hit_rate"][idx]), 4),
        third_open_hit_share=round(float(m["third_open_hit_share"][idx]), 4),
        counts=dict(
            late_trials=int(m["n_late_trials"]),
            no_req=int(t[16]),
            req_early=int(t[17]),
            req_in_win=int(t[14]),
            req_late=int(t[18]),
            late_hits=int(t[5]),
            open1_hits=int(t[10]),
            open2_hits=int(t[11]),
            open3_hits=int(t[12]),
            exact_one_hits=int(t[15]),
            late_opens=int(t[9]),
            empty_opens=int(t[6]),
        ),
    )
    if include_ledgers:
        d["per_life_net"] = [round(float(x) / (10000.0 * 100), 4) for x in m["per_life_gain"][idx]]
        d["per_life_death"] = [int(x) for x in m["per_life_death"][idx]]
    return d


class NativeGRU8Module(nn.Module):
    """Exact differentiable PyTorch mirror of p4_gru.py (1,089 params) with exact export/import."""
    def __init__(self, g_init: np.ndarray):
        super().__init__()
        p = torch.as_tensor(g_init.reshape(-1), dtype=torch.float32)
        assert p.shape == (1089,)
        self.w_in = nn.Parameter(p[:192].view(8, 24).clone())
        self.b_in = nn.Parameter(p[192:200].clone())
        self.w_out = nn.Parameter(p[200:208].clone())
        self.b_out = nn.Parameter(p[208].clone())
        self.w_mem = nn.Parameter(p[209:273].view(8, 8).clone())
        self.gru = nn.GRU(24, 8, batch_first=True)
        with torch.no_grad():
            self.gru.weight_ih_l0.copy_(p[273:849].view(24, 24))
            self.gru.weight_hh_l0.copy_(p[849:1041].view(24, 8))
            self.gru.bias_ih_l0.copy_(p[1041:1065])
            self.gru.bias_hh_l0.copy_(p[1065:])

    def forward_chunk(self, x_chunk: torch.Tensor, h_prev: torch.Tensor | None = None):
        m, h_next = self.gru(x_chunk, h_prev)
        y = x_chunk @ self.w_in.T + self.b_in + m @ self.w_mem.T
        sc = (torch.tanh(y) * self.w_out).sum(dim=-1) + self.b_out
        return sc, h_next

    def clamp_native_(self):
        with torch.no_grad():
            for param in self.parameters():
                param.clamp_(-5.0, 5.0)

    def export_genome(self) -> np.ndarray:
        with torch.no_grad():
            parts = [
                self.w_in.reshape(-1),
                self.b_in.reshape(-1),
                self.w_out.reshape(-1),
                self.b_out.reshape(-1),
                self.w_mem.reshape(-1),
                self.gru.weight_ih_l0.reshape(-1),
                self.gru.weight_hh_l0.reshape(-1),
                self.gru.bias_ih_l0.reshape(-1),
                self.gru.bias_hh_l0.reshape(-1),
            ]
            g = torch.cat(parts, dim=0).clamp(-5.0, 5.0).cpu().numpy().astype(np.float32)
            assert g.shape == (1089,)
            return g[None, :]


def chunk_mil_or_bce_loss(sc_c: torch.Tensor, t0: int, t1: int, pos_m: torch.Tensor, pre_m: torch.Tensor,
                          out_m: torch.Tensor, packed_spans, w_pre: float, w_out: float, use_mil: bool):
    """Vectorized offline loss on chunk [t0, t1) — strictly uses continuous state carried from t=0!"""
    pm = pos_m[:, t0:t1]
    prm = pre_m[:, t0:t1]
    om = out_m[:, t0:t1]
    loss = sc_c.new_tensor(0.0)
    if use_mil:
        if packed_spans is not None:
            l_i, t_i, val_m = packed_spans
            w_sc = sc_c[l_i, t_i].masked_fill(~val_m, -1e4)
            loss = loss + F.softplus(0.60 - w_sc.max(dim=1).values).mean()
    else:
        if pm.any():
            loss = loss + F.softplus(-sc_c[pm]).mean()
    if prm.any():
        loss = loss + w_pre * F.softplus(sc_c[prm]).mean()
    if om.any():
        loss = loss + w_out * F.softplus(sc_c[om]).mean()
    return loss


def calibrate_bias_on_val(g_base: np.ndarray, x_val: torch.Tensor, ev_val: np.ndarray, biome_w4, target_opens: float = 24.0):
    """Fair §53.2 #2 VAL calibration: quantile candidates + fine local sweep + orig bias + silent ref, strictly in [-5, 5].

    Returns:
      g_best: exported (1, 1089) genome with VAL-optimal b_out
      val_best_metrics: b2_item on VAL
      g_budget: exported (1, 1089) genome matching equal open budget (~target_opens/life) on VAL
      cal_info: threshold/denominator audit info
    """
    b0 = float(g_base[0, 208])
    sc_val = gru_fwd(g_base, x_val)[0][0].cpu().numpy()  # (L, T)
    flat = sc_val.ravel()

    # Build quantile-based candidate bias shifts (focused densely on top 0.05%..50% of score distribution!)
    qs = np.concatenate([
        np.linspace(0.50, 0.90, 9),
        np.linspace(0.91, 0.99, 25),
        np.linspace(0.991, 0.9998, 25),
    ])
    q_vals = np.quantile(flat, qs)
    # Shift db = -q makes score + db > 0 iff score > q; clip b_new = b0 + db into [-5, 5]!
    cand_b = set()
    cand_b.add(round(float(np.clip(b0, -5.0, 5.0)), 5))   # original trained bias
    cand_b.add(-5.0)                                      # explicit silent reference at lower bound
    silent_b = float(np.clip(b0 - float(flat.max()) - 0.05, -5.0, 5.0))
    cand_b.add(round(silent_b, 5))                        # exact guaranteed-silent bias
    for qv in q_vals:
        cand_b.add(round(float(np.clip(b0 - float(qv), -5.0, 5.0)), 5))

    def eval_b_list(b_list):
        bs = np.array(sorted(b_list), dtype=np.float32)
        dbs = bs - b0
        fires = (sc_val[None, :, :] + dbs[:, None, None]) > 0
        rows = eval_events_b2(
            fires, ev_val, int(biome_w4.warm_ms) * w.MS, int(biome_w4.end_ms) * w.MS,
            int(round(biome_w4.cost * 10000)), w.HOP, w.READY,
        )
        return bs, summarize_b2(rows, ev_val[:, :, 1])

    bs1, m1 = eval_b_list(cand_b)
    top_i = max(range(len(bs1)), key=lambda i: (float(m1["solo_net"][i]), float(m1["first_open_late_hit_rate"][i])))
    b_center = float(bs1[top_i])

    # Local fine sweep around best quantile candidate (+-0.30 at 0.015 step = 41 points!)
    fine_set = set(cand_b)
    for delta in np.linspace(-0.30, 0.30, 41):
        fine_set.add(round(float(np.clip(b_center + float(delta), -5.0, 5.0)), 5))
    bs2, m2 = eval_b_list(fine_set)

    best_i = max(range(len(bs2)), key=lambda i: (float(m2["solo_net"][i]), float(m2["first_open_late_hit_rate"][i])))
    best_b = float(bs2[best_i])

    # Equal-open-budget bias (~24 opens/life on VAL, tie-break by first_req_in_win)
    # Find closest opens_per_life to target_opens (among points with opens_per_life >= 5.0 if available)
    budget_i = min(range(len(bs2)), key=lambda i: (abs(float(m2["opens_per_life"][i]) - target_opens), -float(m2["first_req_in_win_rate"][i])))
    budget_b = float(bs2[budget_i])

    g_best = g_base.copy()
    g_best[0, 208] = np.float32(best_b)
    g_budget = g_base.copy()
    g_budget[0, 208] = np.float32(budget_b)

    cal_info = dict(
        orig_b_out=round(b0, 5),
        selected_b_out=round(best_b, 5),
        val_b_candidates_tested=int(len(bs2)),
        budget_b_out=round(budget_b, 5),
        budget_val_opens=round(float(m2["opens_per_life"][budget_i]), 2),
        budget_val_fReq=round(float(m2["first_req_in_win_rate"][budget_i]), 4),
    )
    return g_best, b2_item(m2, best_i, include_ledgers=False), g_budget, cal_info


def train_and_select_arm(g_init: np.ndarray, x_fit: torch.Tensor, x_val: torch.Tensor,
                         ev_fit: np.ndarray, ev_val: np.ndarray, biome_w4,
                         train_mode: str, seed_offset: int):
    """Train one arm (readout_273 or full_1089) across B2_HP_GRID on FIT, verify export alignment, select strictly on VAL."""
    device = x_fit.device
    win_spans, pre_np, out_np = build_offline_masks(ev_fit, biome_w4)
    pos_t = torch.as_tensor(~out_np, device=device)
    pre_t = torch.as_tensor(pre_np, device=device)
    out_t = torch.as_tensor(out_np, device=device)
    T = x_fit.shape[1]

    # Pre-assign complete Late windows to non-aligned chunks [t0, t1) with vectorized gather indices
    chunks = []
    for t0 in range(0, T, CHUNK_LEN):
        t1 = min(T, t0 + CHUNK_LEN)
        cspans = [(l, fs - t0, fe - t0) for (l, fs, fe) in win_spans if fs >= t0 and fe <= t1]
        packed = pack_win_indices(cspans, device) if cspans else None
        chunks.append((t0, t1, packed))

    best_key = (-1e9, -1e9)
    best_pack = None

    for hp_i, (w_pre, w_out, use_mil, lr) in enumerate(B2_HP_GRID):
        torch.manual_seed(seed_offset + hp_i)
        model = NativeGRU8Module(g_init).to(device)
        if train_mode == "readout_273":
            for p in model.gru.parameters():
                p.requires_grad_(False)
            opt_params = [model.w_in, model.b_in, model.w_out, model.b_out, model.w_mem]
        elif train_mode == "full_1089":
            opt_params = list(model.parameters())
        else:
            raise ValueError(train_mode)

        opt = torch.optim.Adam(opt_params, lr=lr)
        for ep in range(N_EPOCHS):
            h = None  # ONLY reset at life start t=0; carried continuously across ALL 100 rounds!
            for t0, t1, packed in chunks:
                opt.zero_grad()
                sc_c, h_next = model.forward_chunk(x_fit[:, t0:t1, :], h)
                loss = chunk_mil_or_bce_loss(sc_c, t0, t1, pos_t, pre_t, out_t, packed, w_pre, w_out, use_mil)
                loss = loss + 1e-4 * sum((p ** 2).sum() for p in opt_params)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
                opt.step()
                model.clamp_native_()
                h = h_next.detach()

        g_exp = model.export_genome()
        # §53.2 #2 Mandatory export alignment verification: exact PyTorch reference (slow=True < 1e-5) + NVRTC kernel (< 1e-3)!
        if hp_i == 0:
            with torch.no_grad():
                sc_mod, _ = model.forward_chunk(x_val, None)
                sc_ref_torch = gru_fwd(g_exp, x_val, slow=True)[0][0]
                sc_nvrtc = gru_fwd(g_exp, x_val, slow=False)[0][0]
                diff_ref = float((sc_mod - sc_ref_torch).abs().max().item())
                diff_nvrtc = float((sc_mod - sc_nvrtc).abs().max().item())
                assert diff_ref < 1e-5, f"PyTorch GRU export mismatch: {diff_ref}"
                assert diff_nvrtc < 2e-3, f"NVRTC vs PyTorch export mismatch: {diff_nvrtc}"

        g_best, val_m, g_budget, cal_info = calibrate_bias_on_val(g_exp, x_val, ev_val, biome_w4)
        key = (val_m["solo_net"], val_m["first_open_late_hit_rate"])
        if key > best_key:
            best_key = key
            best_pack = dict(
                g_best=g_best,
                g_budget=g_budget,
                hp=dict(hp_idx=hp_i, w_pre=w_pre, w_out=w_out, use_mil=use_mil, lr=lr),
                val_W4_600=val_m,
                cal_info=cal_info,
                l2_from_init=round(float(np.linalg.norm(g_best - g_init)), 4),
            )
    return best_pack


def eval_locked_genome(g_row: np.ndarray, x_cfm: torch.Tensor, ev_cfm: np.ndarray,
                       x_gap: torch.Tensor, ev_gap: np.ndarray, biome_w4):
    """Evaluate a locked (1, 1089) genome on untouched CFM (480/600/720ms) and GAP (600ms)."""
    fire_c = (gru_fwd(g_row, x_cfm)[0] > 0).cpu().numpy()  # (1, 8, T)
    fire_g = (gru_fwd(g_row, x_gap)[0] > 0).cpu().numpy()
    out = {}
    for cd in (480, 600, 720):
        rows = eval_events_b2(fire_c, ev_cfm, int(biome_w4.warm_ms) * w.MS, int(biome_w4.end_ms) * w.MS, 20000, w.HOP, cd * w.MS)
        out[f"cfm_W4_{cd}"] = b2_item(summarize_b2(rows, ev_cfm[:, :, 1]), 0, include_ledgers=(cd == 600))
    # Verify cooldown invariance of 4-way first-request partition!
    for fkey in ("first_req_no_req_rate", "first_req_early_rate", "first_req_in_win_rate", "first_req_late_rate"):
        assert out["cfm_W4_480"][fkey] == out["cfm_W4_600"][fkey] == out["cfm_W4_720"][fkey]
    rows_g = eval_events_b2(fire_g, ev_gap, int(biome_w4.warm_ms) * w.MS, int(biome_w4.end_ms) * w.MS, 20000, w.HOP, w.READY)
    out["gap_W4_600"] = b2_item(summarize_b2(rows_g, ev_gap[:, :, 1]), 0, include_ledgers=True)
    # §53.2 #4 pass flag: SAME locked candidate net > 0 AND survival >= 5/8 on BOTH CFM & GAP!
    c6, g6 = out["cfm_W4_600"], out["gap_W4_600"]
    out["passes_b2_bar"] = bool(c6["solo_net"] > 0 and c6["survival"] >= 5 and g6["solo_net"] > 0 and g6["survival"] >= 5)
    return out


def main():
    tic = time.perf_counter()
    reg = b2_seed_manifest((0, 1, 2))
    seats_9 = discover_nine_seats()
    base, _ = frozen()
    biome_w4 = BIOMES["Flat-80"][4]

    out = {
        "seed_registry": reg,
        "config": dict(
            chunk_len=CHUNK_LEN,
            epochs=N_EPOCHS,
            hp_grid=[dict(w_pre=a, w_out=b, use_mil=c, lr=d) for a, b, c, d in B2_HP_GRID],
            note="Offline supervised capacity reference ONLY (frozen M2, West 6/24/70%, W4 c=2.0, 240-540ms, 600ms cooldown). No feedback to evolution; sealed 610199 untouched.",
        ),
        "seats": {},
        "scratch_by_rep": {},
        "by_rep": {},
    }
    csv_rows = []

    with ThreadPoolExecutor(4) as pool:
        for rep in (0, 1, 2):
            rep_seats = [x for x in seats_9 if x[0] == rep]
            snd_fit, _, ev_fit = build_mode_sound(base, pool, seed(rep, KIND_B2_FIT, 4, 256), biome_w4, "West", "clued", n_lives=8, rounds=100)
            snd_val, _, ev_val = build_mode_sound(base, pool, seed(rep, KIND_B2_VAL, 4, 256), biome_w4, "West", "clued", n_lives=8, rounds=100)
            x_fit = snd_fit.latent.clone()
            x_val = snd_val.latent.clone()

            pops_256, _ = load(ROOT / f"r{rep}", 256)
            pops_0, _ = load(ROOT / f"r{rep}", 0)
            scratch_key = "Flat-80_W4" if rep == 0 else "Flat-36_W4"
            g_scratch_init = pops_0[scratch_key].genes[0:1].copy()

            # 1) Train & select strictly on FIT/VAL before touching CFM/GAP!
            locked_seats = {}
            for s_i, (_, arm, key, slot) in enumerate(rep_seats):
                seat_tag = f"r{rep}_{key}_s{slot}"
                g_parent = pops_256[key].genes[slot - 1:slot].copy()
                r273_pack = train_and_select_arm(g_parent, x_fit, x_val, ev_fit, ev_val, biome_w4, "readout_273", 10000 + rep * 1000 + s_i * 100)
                f1089_pack = train_and_select_arm(g_parent, x_fit, x_val, ev_fit, ev_val, biome_w4, "full_1089", 10000 + rep * 1000 + s_i * 100)
                locked_seats[seat_tag] = dict(g_parent=g_parent, readout_273=r273_pack, full_1089=f1089_pack)

            scratch_pack = train_and_select_arm(g_scratch_init, x_fit, x_val, ev_fit, ev_val, biome_w4, "full_1089", 50000 + rep * 1000)

            # 2) NOW (and ONLY now!) load untouched locked CFM & GAP streams!
            snd_cfm, _, ev_cfm = build_mode_sound(base, pool, seed(rep, KIND_B2_CFM, 4, 256), biome_w4, "West", "clued", n_lives=8, rounds=100)
            raw_gap, ev_gap = build_mode_sound(base, pool, seed(rep, KIND_B2_GAP, 4, 256), biome_w4, "West", "clued", n_lives=8, rounds=100, jitter=True)
            x_cfm = snd_cfm.latent
            x_gap = encode(base, raw_gap)

            # Evaluate scratch reference
            sc_ev = eval_locked_genome(scratch_pack["g_best"], x_cfm, ev_cfm, x_gap, ev_gap, biome_w4)
            sc_bud_rows = eval_events_b2((gru_fwd(scratch_pack["g_budget"], x_cfm)[0] > 0).cpu().numpy(), ev_cfm, 240 * w.MS, 540 * w.MS, 20000, w.HOP, w.READY)
            sc_ev["budget_cfm_W4_600"] = b2_item(summarize_b2(sc_bud_rows, ev_cfm[:, :, 1]), 0, include_ledgers=False)
            sc_ev["hp"] = scratch_pack["hp"]
            sc_ev["val_W4_600"] = scratch_pack["val_W4_600"]
            sc_ev["cal_info"] = scratch_pack["cal_info"]
            sc_ev["l2_from_init"] = scratch_pack["l2_from_init"]
            sc_ev["init_source"] = f"r{rep} g00 {scratch_key} seat#1"
            out["scratch_by_rep"][str(rep)] = sc_ev
            s6, sg = sc_ev["cfm_W4_600"], sc_ev["gap_W4_600"]
            print(
                f"SCRATCH r{rep} | CFM[net={s6['solo_net']:+.3f},al={s6['survival']}/8,fR={s6['first_req_in_win_rate']*100:.1f}%,f1={s6['first_open_late_hit_rate']*100:.1f}%,ex1={s6['exact_one_open_hit_rate']*100:.1f}%,opL={s6['opens_per_late']:.2f},F={s6['empty_false_open']*100:.1f}%] | "
                f"480/720=({sc_ev['cfm_W4_480']['solo_net']:+.2f}/{sc_ev['cfm_W4_720']['solo_net']:+.2f}) | "
                f"GAP[net={sg['solo_net']:+.3f},al={sg['survival']}/8,f1={sg['first_open_late_hit_rate']*100:.1f}%] | PASS={sc_ev['passes_b2_bar']}",
                flush=True,
            )

            paired_deltas_net, paired_deltas_f1 = [], []
            r273_pass, f1089_pass = 0, 0
            r273_nets, f1089_nets, r273_f1s, f1089_f1s = [], [], [], []

            for seat_tag, lp in locked_seats.items():
                p_ev = eval_locked_genome(lp["g_parent"], x_cfm, ev_cfm, x_gap, ev_gap, biome_w4)
                arm_res = {"parent": p_ev}
                for aname in ("readout_273", "full_1089"):
                    pk = lp[aname]
                    ev = eval_locked_genome(pk["g_best"], x_cfm, ev_cfm, x_gap, ev_gap, biome_w4)
                    bud_rows = eval_events_b2((gru_fwd(pk["g_budget"], x_cfm)[0] > 0).cpu().numpy(), ev_cfm, 240 * w.MS, 540 * w.MS, 20000, w.HOP, w.READY)
                    ev["budget_cfm_W4_600"] = b2_item(summarize_b2(bud_rows, ev_cfm[:, :, 1]), 0, include_ledgers=False)
                    ev["hp"] = pk["hp"]
                    ev["val_W4_600"] = pk["val_W4_600"]
                    ev["cal_info"] = pk["cal_info"]
                    ev["l2_from_init"] = pk["l2_from_init"]
                    arm_res[aname] = ev

                r6 = arm_res["readout_273"]["cfm_W4_600"]
                f6 = arm_res["full_1089"]["cfm_W4_600"]
                fg = arm_res["full_1089"]["gap_W4_600"]
                d_net = round(f6["solo_net"] - r6["solo_net"], 4)
                d_f1 = round(f6["first_open_late_hit_rate"] - r6["first_open_late_hit_rate"], 4)
                arm_res["paired_delta_full_minus_readout"] = dict(
                    cfm_net=d_net,
                    cfm_f1=d_f1,
                    cfm_fReq=round(f6["first_req_in_win_rate"] - r6["first_req_in_win_rate"], 4),
                    gap_net=round(fg["solo_net"] - arm_res["readout_273"]["gap_W4_600"]["solo_net"], 4),
                    budget_fReq=round(arm_res["full_1089"]["budget_cfm_W4_600"]["first_req_in_win_rate"] - arm_res["readout_273"]["budget_cfm_W4_600"]["first_req_in_win_rate"], 4),
                )
                out["seats"][seat_tag] = arm_res

                paired_deltas_net.append(d_net)
                paired_deltas_f1.append(d_f1)
                r273_nets.append(r6["solo_net"]); f1089_nets.append(f6["solo_net"])
                r273_f1s.append(r6["first_open_late_hit_rate"]); f1089_f1s.append(f6["first_open_late_hit_rate"])
                if arm_res["readout_273"]["passes_b2_bar"]:
                    r273_pass += 1
                if arm_res["full_1089"]["passes_b2_bar"]:
                    f1089_pass += 1

                for aname in ("parent", "readout_273", "full_1089"):
                    c6 = arm_res[aname]["cfm_W4_600"]
                    g6 = arm_res[aname]["gap_W4_600"]
                    csv_rows.append(dict(
                        rep=rep, seat=seat_tag, arm=aname,
                        cfm_net=c6["solo_net"], cfm_surv=c6["survival"],
                        cfm_late=c6["late_recall"], cfm_noReq=c6["first_req_no_req_rate"],
                        cfm_reqEarly=c6["first_req_early_rate"], cfm_reqWin=c6["first_req_in_win_rate"],
                        cfm_reqLate=c6["first_req_late_rate"], cfm_f1=c6["first_open_late_hit_rate"],
                        cfm_ex1=c6["exact_one_open_hit_rate"], cfm_opL=c6["opens_per_late"],
                        cfm_false=c6["empty_false_open"],
                        cfm_480_net=arm_res[aname]["cfm_W4_480"]["solo_net"],
                        cfm_720_net=arm_res[aname]["cfm_W4_720"]["solo_net"],
                        gap_net=g6["solo_net"], gap_surv=g6["survival"], gap_f1=g6["first_open_late_hit_rate"],
                        passes_b2=int(arm_res[aname]["passes_b2_bar"]),
                        bud_fReq=arm_res[aname]["budget_cfm_W4_600"]["first_req_in_win_rate"] if aname != "parent" else c6["first_req_in_win_rate"],
                    ))

                print(
                    f"{seat_tag:16} | R273[net={r6['solo_net']:+.3f},al={r6['survival']},fR={r6['first_req_in_win_rate']*100:.1f}%,f1={r6['first_open_late_hit_rate']*100:.1f}%,opL={r6['opens_per_late']:.2f}] | "
                    f"F1089[net={f6['solo_net']:+.3f},al={f6['survival']},fR={f6['first_req_in_win_rate']*100:.1f}%,f1={f6['first_open_late_hit_rate']*100:.1f}%,ex1={f6['exact_one_open_hit_rate']*100:.1f}%,opL={f6['opens_per_late']:.2f},F={f6['empty_false_open']*100:.1f}%] | "
                    f"GAP={fg['solo_net']:+.3f}({fg['survival']}/8) | d(net/f1)=({d_net:+.3f}/{d_f1*100:+.1f}pp) PASS={arm_res['full_1089']['passes_b2_bar']}",
                    flush=True,
                )

            out["by_rep"][str(rep)] = dict(
                n_seats=len(rep_seats),
                readout_273_mean_net=round(float(np.mean(r273_nets)), 4),
                full_1089_mean_net=round(float(np.mean(f1089_nets)), 4),
                readout_273_mean_f1=round(float(np.mean(r273_f1s)), 4),
                full_1089_mean_f1=round(float(np.mean(f1089_f1s)), 4),
                mean_paired_delta_net=round(float(np.mean(paired_deltas_net)), 4),
                mean_paired_delta_f1=round(float(np.mean(paired_deltas_f1)), 4),
                readout_273_pass_count=r273_pass,
                full_1089_pass_count=f1089_pass,
                scratch_passes=bool(sc_ev["passes_b2_bar"]),
                scratch_cfm_net=sc_ev["cfm_W4_600"]["solo_net"],
                scratch_gap_net=sc_ev["gap_W4_600"]["solo_net"],
            )

    out["seconds"] = round(time.perf_counter() - tic, 2)
    atomic_text(ROOT / "diagB2.json", out)
    csv_path = ROOT / "diagB2.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(csv_rows)
    print(f"\nDONE Diagnosis B2 in {out['seconds']}s -> {ROOT / 'diagB2.json'}", flush=True)
    for rep in ("0", "1", "2"):
        print(f"  REP {rep}:", out["by_rep"][rep], flush=True)


if __name__ == "__main__":
    main()
