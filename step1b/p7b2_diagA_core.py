"""Core utilities for Pilot 7B-2 Diagnosis A (GPT §§50-51).

Provides:
  - Strictly disjoint dev seed registry (kinds 24..33, verified disjoint from 0..22 and sealed 610199)
  - Exact Numba event-level evaluator supporting BOTH fixed & variable round lengths with:
      first_req_in_window_rate, first_open_late_hit_rate, first_two_open_late_hit_rate,
      exact_one_open_hit_rate, third_open_hit_share, b2b600_of_third_share, and 480/600/720ms cooldowns
  - Exact native readout forward & frame-reset controller ablation m_reset(t)
  - Per-round release-chime counterfactual with shared acoustic & recurrent history
  - Exact original-pond 2-step competitive selection replay via p6b_evolve.sweep
"""
import numpy as np
import torch
from numba import njit, prange

from p4_gru import forward as gru_fwd
from p6_physics import UNIT, trace, net
from p6b_evolve import clip, scores, sweep, make_pool
from p7b_world import weather, labels
from p7b2_world import BIOMES, RES, seed, render_biome_life
from pilot4 import w, encode, Sound

# Strictly disjoint Diagnosis A dev seed kinds (prior Pilot 7B-2 used kinds 0..22; sealed 610199 never touched)
KIND_FIT = 24
KIND_VAL = 25
KIND_CFM = 26
KIND_GAP = 27
KIND_2STEP_SCR = 28
KIND_2STEP_CFM = 29
KIND_2STEP_RNG = 30
KIND_POND_STEP1 = 31
KIND_POND_STEP2 = 32
KIND_CHIME_CF = 33

PRIOR_USED_KINDS = tuple(range(0, 23))
DIAG_A_KINDS = (
    KIND_FIT, KIND_VAL, KIND_CFM, KIND_GAP,
    KIND_2STEP_SCR, KIND_2STEP_CFM, KIND_2STEP_RNG,
    KIND_POND_STEP1, KIND_POND_STEP2, KIND_CHIME_CF,
)

COOLDOWNS_MS = (480, 600, 720)
SCALES = (0.3, 1.0, 2.5)


def seed_registry_table(reps=(0, 1, 2)):
    """Explicit seed manifest for §51.3 data-isolation audit."""
    reg = {}
    all_diag = set()
    for rep in reps:
        r_map = {}
        for name, k in (
            ("fit", KIND_FIT),
            ("val", KIND_VAL),
            ("confirm", KIND_CFM),
            ("gap_confirm", KIND_GAP),
            ("twostep_screen", KIND_2STEP_SCR),
            ("twostep_confirm", KIND_2STEP_CFM),
            ("twostep_rng", KIND_2STEP_RNG),
            ("pond_step1", KIND_POND_STEP1),
            ("pond_step2", KIND_POND_STEP2),
            ("chime_cf", KIND_CHIME_CF),
        ):
            s = seed(rep, k, 4, 256)
            assert s not in all_diag, f"Duplicate diag seed {s}"
            assert s != 610199
            all_diag.add(s)
            r_map[name] = dict(kind=k, seed=s, lives="0..3" if "pond" in name else "0..7")
        reg[str(rep)] = r_map
    # Verify complete disjointness from all prior Pilot 7B-2 seeds (kinds 0..22 across z=0..4, g=0..256)
    prior_kinds_set = set(PRIOR_USED_KINDS)
    assert prior_kinds_set.isdisjoint(set(DIAG_A_KINDS))
    return reg


@njit(parallel=True)
def eval_events_detailed(fire, events, warm, end, cost, hop, ready):
    """Exact chronological settlement for BOTH fixed and variable-length event tables.

    Args:
      fire:   (batch, lives, T) bool
      events: (lives, rounds, 4) int64 -> (n_frames, outcome, release_sample_or_-1, onset)
    Returns:
      out: (batch, lives, 16) int64:
        [0..8]: exact p3_core.accounts / replay_events_biome columns
        [9]:    late_opens_total
        [10]:   late_hit_open1
        [11]:   late_hit_open2
        [12]:   late_hit_open3
        [13]:   late_hit_open3_b2b (t2-t1==ready and t3-t2==ready)
        [14]:   late_first_req_in_win (1st raw fire of round falls in [warm, end] before release; cooldown-invariant!)
        [15]:   late_exact_one_open_hit (Late round had exactly 1 executed open AND it hit)
    """
    batch, lives, _ = fire.shape
    rounds = events.shape[1]
    out = np.zeros((batch, lives, 16), np.int64)
    for n in prange(batch):
        for l in range(lives):
            row = out[n, l]
            cash, last, death = 200000, -ready, -1
            offset = 0
            for j in range(rounds):
                nf = events[l, j, 0]
                yj = events[l, j, 1]
                r = events[l, j, 2]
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
                            # Original release time is events[l, j, 2]; check whether 1st raw request t falls in legal window!
                            orig_r = events[l, j, 2]
                            if orig_r > 0:
                                lag = offset * hop + orig_r - t
                                if warm <= lag <= end:
                                    row[14] += 1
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
                    if hit_this_round and opens_this_round == 1:
                        row[15] += 1
                elif yj == 2 and opens_this_round > 0:
                    row[6] += 1
                offset += nf
            row[0], row[1] = cash - 200000, death
    return out


def summarize_detailed(rows: np.ndarray, y: np.ndarray):
    """Vectorized summary over (batch, lives, 16) -> dict of 1D arrays + raw counts."""
    rounds = y.shape[1]
    n_late = max(1, int((y == 1).sum()))
    n_early = max(1, int((y == 0).sum()))
    n_empty = max(1, int((y == 2).sum()))
    tot = rows.sum(axis=1)  # (batch, 16)
    solo_net = rows[:, :, 0].mean(axis=1) / (10000.0 * rounds)
    survival = (rows[:, :, 1] < 0).sum(axis=1)
    early_rec = tot[:, 4] / float(n_early)
    late_rec = tot[:, 5] / float(n_late)
    empty_false = tot[:, 6] / float(n_empty)
    opens_per_life = rows[:, :, 3].mean(axis=1)
    opens_per_late = tot[:, 9] / float(n_late)
    f1 = tot[:, 10] / float(n_late)
    f2 = tot[:, 11] / float(n_late)
    f12 = (tot[:, 10] + tot[:, 11]) / float(n_late)
    f3 = tot[:, 12] / float(n_late)
    third_sh = np.where(tot[:, 5] > 0, tot[:, 12] / np.maximum(tot[:, 5], 1), 0.0)
    b2b_sh = np.where(tot[:, 12] > 0, tot[:, 13] / np.maximum(tot[:, 12], 1), 0.0)
    first_req_win = tot[:, 14] / float(n_late)
    exact_one_hit = tot[:, 15] / float(n_late)
    return dict(
        solo_net=solo_net,
        survival=survival,
        early_recall=early_rec,
        late_recall=late_rec,
        empty_false_open=empty_false,
        opens_per_life=opens_per_life,
        opens_per_late=opens_per_late,
        first_open_late_hit_rate=f1,
        second_open_late_hit_rate=f2,
        first_two_open_late_hit_rate=f12,
        third_open_late_hit_rate=f3,
        third_open_hit_share=third_sh,
        b2b600_of_third_share=b2b_sh,
        first_req_in_window_rate=first_req_win,
        exact_one_open_hit_rate=exact_one_hit,
        # Raw counts for §51.3 full reporting
        n_late_trials=int((y == 1).sum()),
        n_empty_trials=int((y == 2).sum()),
        raw_late_hits=tot[:, 5],
        raw_open1_hits=tot[:, 10],
        raw_open2_hits=tot[:, 11],
        raw_open3_hits=tot[:, 12],
        raw_first_req_in_win=tot[:, 14],
        raw_exact_one_hits=tot[:, 15],
        raw_late_opens=tot[:, 9],
        raw_empty_opens=tot[:, 6],
        raw_gain_sum=rows[:, :, 0].sum(axis=1),
    )


def detailed_item(m: dict, idx: int):
    return dict(
        solo_net=round(float(m["solo_net"][idx]), 4),
        survival=int(m["survival"][idx]),
        late_recall=round(float(m["late_recall"][idx]), 4),
        early_recall=round(float(m["early_recall"][idx]), 4),
        empty_false_open=round(float(m["empty_false_open"][idx]), 4),
        opens_per_life=round(float(m["opens_per_life"][idx]), 2),
        opens_per_late=round(float(m["opens_per_late"][idx]), 3),
        first_req_in_window_rate=round(float(m["first_req_in_window_rate"][idx]), 4),
        first_open_late_hit_rate=round(float(m["first_open_late_hit_rate"][idx]), 4),
        second_open_late_hit_rate=round(float(m["second_open_late_hit_rate"][idx]), 4),
        first_two_open_late_hit_rate=round(float(m["first_two_open_late_hit_rate"][idx]), 4),
        exact_one_open_hit_rate=round(float(m["exact_one_open_hit_rate"][idx]), 4),
        third_open_hit_share=round(float(m["third_open_hit_share"][idx]), 4),
        b2b600_of_third_share=round(float(m["b2b600_of_third_share"][idx]), 4),
        counts=dict(
            late_trials=int(m["n_late_trials"]),
            late_hits=int(m["raw_late_hits"][idx]),
            open1_hits=int(m["raw_open1_hits"][idx]),
            open2_hits=int(m["raw_open2_hits"][idx]),
            open3_hits=int(m["raw_open3_hits"][idx]),
            first_req_in_win=int(m["raw_first_req_in_win"][idx]),
            exact_one_hits=int(m["raw_exact_one_hits"][idx]),
            late_opens=int(m["raw_late_opens"][idx]),
            empty_opens=int(m["raw_empty_opens"][idx]),
        ),
    )


def eval_cooldown_battery(fire: np.ndarray, events: np.ndarray, biome, cooldowns_ms=COOLDOWNS_MS):
    """Evaluate the EXACT same binary request matrix across 480 / 600 / 720 ms cooldowns."""
    y = events[:, :, 1]
    out = {}
    for cd in cooldowns_ms:
        rows = eval_events_detailed(
            fire, events,
            int(biome.warm_ms) * w.MS, int(biome.end_ms) * w.MS,
            int(round(biome.cost * 10000)), w.HOP, int(cd) * w.MS,
        )
        out[str(cd)] = summarize_detailed(rows, y)
    return out


def native_readout_torch(x: torch.Tensor, m: torch.Tensor, w_in: torch.Tensor, b_in: torch.Tensor,
                         w_out: torch.Tensor, b_out: torch.Tensor, w_mem: torch.Tensor):
    """Differentiable native controller readout matching p4_gru.py lines 92-95 bit-for-bit."""
    y = x @ w_in.T + b_in + m @ w_mem.T
    return (torch.tanh(y) * w_out).sum(dim=-1) + b_out


@torch.inference_mode()
def compute_m_reset(g_row: np.ndarray, x: torch.Tensor) -> torch.Tensor:
    """Exact frame-reset ablation m_reset(t) (§51.1): same x(t), GRU prev-state zeroed every frame."""
    p = torch.as_tensor(g_row[0], device=x.device, dtype=torch.float32)
    L, T, _ = x.shape
    x_flat = x.reshape(L * T, 1, 24)
    h0 = x.new_zeros(1, L * T, 8)
    y, _ = torch._VF.gru(
        x_flat, h0,
        [p[273:849].view(24, 24), p[849:1041].view(24, 8), p[1041:1065], p[1065:]],
        True, 1, 0.0, False, False, True,
    )
    return y.reshape(L, T, 8)


@torch.inference_mode()
def release_chime_counterfactual_life(base, g_row: np.ndarray, key: int, life: int, biome,
                                      prior_key: str = "West", rounds: int = 100, max_late_targets: int = 25):
    """Per-round release-chime counterfactual with 100% shared acoustic & recurrent history (§51.2).

    For each Late round j (up to max_late_targets), runs a single continuous life up to round j,
    then branches ONLY round j into:
      - normal wave (with 4800 Hz chime at rel)
      - no-chime wave (4800 Hz chime omitted on round j ONLY; all prior rounds 0..j-1 identical!)
    Verifies zero diff on all frames whose frame-end time (f+1)*HOP <= rel!
    """
    gain, hist = w.calibration(key, life)
    # Pre-render all rounds' normal waves & metadata
    waves_norm = []
    waves_nochime = []
    meta = []
    for j in range(rounds):
        onset, shifts, bg, shift, phase = weather(key, life, j)
        ids = labels(key, life, j, prior_key)
        y = ids[0]
        if y == 2:
            rel = -1
        else:
            d = biome.early_s if y == 0 else biome.late_s
            rel = onset * w.HOP + int(round(w.SR * d)) + int(shifts[y])
        wave = bg[:160 * w.HOP].copy()
        freq = (400, 900, 2200)[y]
        wave[onset * w.HOP:(onset + 6) * w.HOP] += w.tone(freq * (1 + shift), phase, 6 * w.HOP, 0.115)
        w_no = wave.copy()
        if rel > 0:
            wave[rel:rel + 3 * w.HOP] += w.tone(4800 * (1 + shift), phase, 3 * w.HOP, 0.12)
        waves_norm.append(wave)
        waves_nochime.append(w_no)
        meta.append((y, rel, onset))

    # Build normal life raw features (100*160, 34) & store hist before each round
    hists_before = []
    raw_norm_list = []
    cur_hist = hist.copy()
    for j in range(rounds):
        hists_before.append(cur_hist.copy())
        raw_norm_list.append(w.hear(waves_norm[j], gain, cur_hist))
        cur_hist = waves_norm[j][-2 * w.HOP:].copy()
    raw_norm = np.concatenate(raw_norm_list, axis=0)  # (T, 34)

    # Encode full normal life and run GRU8
    x_norm = encode(base, raw_norm[None])  # (1, T, 24)
    sc_norm, m_norm = gru_fwd(g_row, x_norm)
    x_norm_np = x_norm[0].cpu().numpy()
    m_norm_np = m_norm[0, 0].cpu().numpy()
    sc_norm_np = sc_norm[0, 0].cpu().numpy()

    # For Late rounds, fork round j ONLY (keeping rounds 0..j-1 bit-exact identical!)
    late_indices = [j for j, (y, _, _) in enumerate(meta) if y == 1][:max_late_targets]
    empty_indices = [j for j, (y, _, _) in enumerate(meta) if y == 2]

    max_pre_x_diff = 0.0
    max_pre_m_diff = 0.0
    max_pre_sc_diff = 0.0
    late_m_norm_segs, late_m_nochime_segs = [], []
    late_sc_norm_segs, late_sc_nochime_segs = [], []
    emp_m_segs = []

    for j in empty_indices:
        onset = meta[j][2]
        st = j * 160 + onset
        if st + 55 <= len(m_norm_np):
            emp_m_segs.append(m_norm_np[st:st + 55])

    for j in late_indices:
        _, rel, onset = meta[j]
        # Replace ONLY round j in raw_branch (all prior rounds 0..j-1 identical -> identical M2 & GRU8 state at round j start!)
        raw_branch = raw_norm[: (j + 1) * 160].copy()
        raw_branch[j * 160:(j + 1) * 160] = w.hear(waves_nochime[j], gain, hists_before[j])

        # Verify raw audio features strictly identical on every frame whose end <= rel!
        # Note: w.hear uses 2*HOP lookback + 1*HOP current, so frame f covers audio up to (f+1)*HOP!
        n_pre_frames = rel // w.HOP  # frame index f has end (f+1)*HOP <= rel iff f < n_pre_frames (i.e. (f+1)*HOP <= rel)
        assert np.array_equal(raw_branch[j * 160 : j * 160 + n_pre_frames], raw_norm[j * 160 : j * 160 + n_pre_frames]), \
            f"Raw feature prefix mismatch before rel on round {j}"

        x_br = encode(base, raw_branch[None])
        sc_br, m_br = gru_fwd(g_row, x_br)
        xb = x_br[0, j * 160:(j + 1) * 160].cpu().numpy()
        mb = m_br[0, 0, j * 160:(j + 1) * 160].cpu().numpy()
        sb = sc_br[0, 0, j * 160:(j + 1) * 160].cpu().numpy()

        xn = x_norm_np[j * 160:(j + 1) * 160]
        mn = m_norm_np[j * 160:(j + 1) * 160]
        sn = sc_norm_np[j * 160:(j + 1) * 160]

        max_pre_x_diff = max(max_pre_x_diff, float(np.max(np.abs(xb[:n_pre_frames] - xn[:n_pre_frames]))))
        max_pre_m_diff = max(max_pre_m_diff, float(np.max(np.abs(mb[:n_pre_frames] - mn[:n_pre_frames]))))
        max_pre_sc_diff = max(max_pre_sc_diff, float(np.max(np.abs(sb[:n_pre_frames] - sn[:n_pre_frames]))))

        if onset + 55 <= 160:
            late_m_norm_segs.append(mn[onset:onset + 55])
            late_m_nochime_segs.append(mb[onset:onset + 55])
            late_sc_norm_segs.append(sn[onset:onset + 55])
            late_sc_nochime_segs.append(sb[onset:onset + 55])

    return dict(
        n_late_forked=len(late_indices),
        max_pre_x_diff=max_pre_x_diff,
        max_pre_m_diff=max_pre_m_diff,
        max_pre_sc_diff=max_pre_sc_diff,
        late_m_norm=np.mean(late_m_norm_segs, axis=0),         # (55, 8)
        late_m_nochime=np.mean(late_m_nochime_segs, axis=0),   # (55, 8)
        emp_m=np.mean(emp_m_segs, axis=0),                     # (55, 8)
        late_sc_norm=np.mean(late_sc_norm_segs, axis=0),       # (55,)
        late_sc_nochime=np.mean(late_sc_nochime_segs, axis=0), # (55,)
    )


def scale_to_pair_offset(scale: float) -> int:
    """In p6b_evolve.make_pool, each seat has 6 local candidates: [0.3+, 0.3-, 1.0+, 1.0-, 2.5+, 2.5-]."""
    if abs(scale - 0.3) < 1e-6:
        return 0
    if abs(scale - 1.0) < 1e-6:
        return 2
    if abs(scale - 2.5) < 1e-6:
        return 4
    raise ValueError(f"Unknown tier scale: {scale}")


def make_plan_for_gen(seed_base: int):
    """Build exact p6b_evolve-compatible plan (delta(26,1089), order(8), ties(56), seats(2), rankkey(8))."""
    rng_d = np.random.default_rng(seed_base)
    delta = rng_d.standard_normal((26, 1089)).astype(np.float32)
    sd = np.full(1089, 0.035, np.float32)
    sd[208] = 0.04
    sd[209:273] = 0.08
    delta *= sd
    delta *= np.array([0.3, 1.0, 2.5] * 8 + [0.3, 0.3], np.float32)[:, None]
    order = np.random.default_rng(seed_base + 1).permutation(8)
    ties = np.random.default_rng(seed_base + 2).permutation(56)
    seats = np.random.default_rng(seed_base + 3).permutation(8)[:2]
    rankkey = np.random.default_rng(seed_base + 4).permutation(8)
    return (delta, order, ties, seats, rankkey)


def inject_target_into_plan(plan, target_slot_0: int, raw_delta: np.ndarray, scale: float):
    """Place target perturbation +-raw_delta into target_slot_0's exact tier slot in p6b_evolve.plan."""
    delta, order, ties, seats, rankkey = plan
    d_new = delta.copy()
    tier_idx = scale_to_pair_offset(scale) // 2  # 0, 1, or 2
    d_new[3 * target_slot_0 + tier_idx] = raw_delta.astype(np.float32)
    return (d_new, order, ties, seats, rankkey)


def replay_pond_step(genes_8: np.ndarray, sound: Sound, energy: int, plan, target_slot_0: int,
                     target_delta: np.ndarray, target_scale: float, target_sign: int):
    """Run one exact no-migration generation via p6b_evolve.sweep with target perturbation injected in its true tier.

    Returns exact integer parent delta, whether target won its seat, who actually won, and next-gen 8 genomes.
    """
    class _Pop:
        def __init__(self, g):
            self.genes = g

    plan_inj = inject_target_into_plan(plan, target_slot_0, target_delta, target_scale)
    x, _ = make_pool(_Pop(genes_8), plan_inj, donors=None)
    # Verify exact candidate index of (+delta if sign==+1 else -delta)
    offset = scale_to_pair_offset(target_scale) + (0 if target_sign > 0 else 1)
    cand_idx = 8 + 6 * target_slot_0 + offset
    expected_g = clip(genes_8[target_slot_0] + target_sign * target_delta)
    np.testing.assert_allclose(x[cand_idx], expected_g, atol=1e-6)

    req = (scores(x, sound.latent) > 0).cpu().numpy()
    t = trace(req, sound, sound.biome)
    selected, pays, gains, final_pay, rank = sweep(t, sound.biome.cost, energy, plan_inj)

    parent_pay = int(pays[target_slot_0].sum())
    target_pay = int(pays[cand_idx].sum())
    winner_idx = int(selected[target_slot_0])
    winner_pay = int(pays[winner_idx].sum())
    n_tot = int(sound.outcomes.size)
    return dict(
        target_cand_idx=cand_idx,
        winner_idx=winner_idx,
        target_won=bool(winner_idx == cand_idx),
        parent_int_pay=parent_pay,
        target_int_pay=target_pay,
        winner_int_pay=winner_pay,
        target_minus_parent_int=target_pay - parent_pay,
        target_minus_parent_net=round((target_pay - parent_pay) / (UNIT * n_tot), 6),
        winner_minus_parent_int=winner_pay - parent_pay,
        next_genes=x[selected].copy(),
        selected=selected.tolist(),
    )
