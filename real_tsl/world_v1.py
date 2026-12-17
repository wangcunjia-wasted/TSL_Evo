"""World v1: Strictly causal simulated harvesting world with 15s EMA, near-silence gate,
independent full-run unclipped ledger, train-only always-on median pricing, and approx_dp_ref checks (§59-§61).
"""

from dataclasses import dataclass, replace
import math
import numpy as np


ALPHA_15S = 1.0 - math.exp(-0.04 / 15.0)
FIXED_OBS_ACTIVE_FRAMES = 21  # §61.2: W20 + 21 active = 41 frames = 1.64s observation window


@dataclass(frozen=True)
class WorldConfigV1:
    version: str = "v1c_final_price"
    warmup_frames: int = 20          # 0.8s primary; 10 (0.4s) & 30 (1.2s) sensitivity
    ref_mode: str = "ema15s"         # "prefix" (v0) or "ema15s" (v1)
    ema_tau_sec: float = 15.0
    ms_floor: float = 1e-9           # denominator floor (1e-5 for v0/v1a; 1e-9 for v1b/v1c)
    ms_quiet: float = 1e-7           # near-silence gate half-weight point on raw pre-gain ms (0.0 disables)
    inflow_cap: float = 2.0
    half_sat: float = 1.0
    r_cap: float = 2.5
    r_leak: float = 0.25
    harvest_rate: float = 1.5
    c_base: float = 0.008
    c_start: float = 2.00
    c_warm: float = 0.35
    c_run: float = 1.08              # replaced by train always-on median harvest in v1c
    e_init: float = 40.0
    start_frame: int = 15            # FIRST_OUTPUT = 15 frames = 0.6s


@dataclass
class SupplyTrace:
    s_raw: np.ndarray                # float64 (T,) ms / ref_scale
    supply: np.ndarray               # float64 (T,) simulated inflow units/frame
    ref_scale: np.ndarray            # float64 (T,) causal denominator after floor
    gate_quiet: np.ndarray           # float64 (T,) near-silence gate weight in [0, 1]
    floor_triggered: np.ndarray      # bool (T,) raw_ref < ms_floor
    quiet_le_thresh: np.ndarray      # bool (T,) raw ms <= ms_quiet (when ms_quiet > 0)


@dataclass
class EpisodeResultV1:
    # Real-death live metrics (never include post-death frames)
    net_energy: float
    alive: bool
    death_frame: int | None
    alive_sec: float
    survival_frac: float
    total_harvest: float
    total_cost: float
    total_extra_fee: float
    total_overflow: float
    startups: int
    false_starts: int
    aborted_warmups: int
    active_frac: float
    net_excl_tail5s: float
    net_tail5s_only: float
    # Truly independent full-run ledger (never stops on death; strictly audit-only, never mixed into live net)
    full_run_unclipped_net: float
    full_run_mean_active_harvest: float
    full_run_active_frames: int
    # Per-frame live traces
    cmds: np.ndarray                 # int8 (T,)
    modes_pre: np.ndarray            # int16 (T,)
    r_pre: np.ndarray                # float32 (T,)
    alive_pre: np.ndarray            # bool (T,) True iff organism was alive entering frame t
    frame_delta_e: np.ndarray        # float32 (T,) realized live delta_e (0 after death)


def breakeven_active_frames(cfg: WorldConfigV1) -> int:
    """§61.2: ceil((c_start + W*(c_warm - c_base)) / (harvest_rate - c_run + c_base))."""
    num = cfg.c_start + cfg.warmup_frames * (cfg.c_warm - cfg.c_base)
    den = cfg.harvest_rate - cfg.c_run + cfg.c_base
    if den <= 1e-9:
        return 999999
    return int(math.ceil(num / den))


def compute_causal_supply_v1(frame_ms: np.ndarray, cfg: WorldConfigV1) -> SupplyTrace:
    """Strictly causal frame-by-frame supply computation (ZERO future leakage, ZERO frame-15 backfill)."""
    ms = np.asarray(frame_ms, dtype=np.float64)
    T = len(ms)
    ref_scale = np.empty(T, dtype=np.float64)
    floor_triggered = np.zeros(T, dtype=bool)

    if T == 0:
        z = np.zeros(0, dtype=np.float64)
        zb = np.zeros(0, dtype=bool)
        return SupplyTrace(z, z, z, z, zb, zb)

    if cfg.ref_mode == "prefix":
        cumsum = np.cumsum(ms)
        counts = np.arange(1, T + 1, dtype=np.float64)
        raw_ref = cumsum / counts
        floor_triggered = raw_ref < cfg.ms_floor
        ref_scale = np.maximum(cfg.ms_floor, raw_ref)
    elif cfg.ref_mode == "ema15s":
        alpha = 1.0 - math.exp(-0.04 / float(cfg.ema_tau_sec))
        ema = float(ms[0])
        for t in range(T):
            raw_ref = ema
            if raw_ref < cfg.ms_floor:
                floor_triggered[t] = True
                ref_scale[t] = cfg.ms_floor
            else:
                ref_scale[t] = raw_ref
            # Strictly causal update AFTER scoring frame t:
            # Frames 0..start_frame-1 build the exact causal prefix mean of frames 0..t (so ema_14 == mean(ms[:15]))
            # without backfilling; frames >= start_frame apply causal EMA with rate alpha.
            if t == 0:
                ema = float(ms[0])
            elif t < cfg.start_frame:
                ema = (ema * t + float(ms[t])) / float(t + 1)
            else:
                ema = (1.0 - alpha) * ema + alpha * float(ms[t])
    else:
        raise ValueError(f"Unknown ref_mode: {cfg.ref_mode}")

    s_raw = ms / ref_scale
    if cfg.ms_quiet > 0.0:
        gate_quiet = ms / (ms + cfg.ms_quiet)
        quiet_le_thresh = ms <= cfg.ms_quiet
    else:
        gate_quiet = np.ones(T, dtype=np.float64)
        quiet_le_thresh = np.zeros(T, dtype=bool)

    supply = cfg.inflow_cap * (s_raw / (s_raw + cfg.half_sat)) * gate_quiet
    return SupplyTrace(
        s_raw=s_raw,
        supply=supply,
        ref_scale=ref_scale,
        gate_quiet=gate_quiet,
        floor_triggered=floor_triggered,
        quiet_le_thresh=quiet_le_thresh,
    )


def body_state_vector_v1(mode: int, r_val: float, cfg: WorldConfigV1) -> np.ndarray:
    W = max(cfg.warmup_frames, 1)
    is_idle = 1.0 if mode == 0 else 0.0
    is_active = 1.0 if mode == cfg.warmup_frames else 0.0
    is_warming = 1.0 if (0 < mode < cfg.warmup_frames) else 0.0
    warm_rem_frac = (float(mode) / float(W)) if is_warming else 0.0
    r_norm = float(r_val) / max(cfg.r_cap, 1e-6)
    return np.array([is_idle, is_warming, is_active, warm_rem_frac, r_norm], dtype=np.float32)


def step_world_state_v1(mode: int, r_val: float, inflow: float, cmd: int, cfg: WorldConfigV1):
    W = cfg.warmup_frames
    if W <= 0:
        raise ValueError("warmup_frames must be >= 1")

    r_avail = r_val * (1.0 - cfg.r_leak) + inflow
    overflow = 0.0
    if r_avail > cfg.r_cap:
        overflow = r_avail - cfg.r_cap
        r_avail = cfg.r_cap

    harvest = 0.0
    started = False
    aborted = False

    if mode == 0:
        if cmd == 1:
            started = True
            cost = cfg.c_start + cfg.c_warm
            next_mode = W if W == 1 else (W - 1)
        else:
            cost = cfg.c_base
            next_mode = 0
    elif mode < W:
        if cmd == 1:
            cost = cfg.c_warm
            next_mode = W if mode == 1 else (mode - 1)
        else:
            aborted = True
            cost = cfg.c_base
            next_mode = 0
    else:
        if cmd == 1:
            cost = cfg.c_run
            harvest = min(r_avail, cfg.harvest_rate)
            r_avail -= harvest
            next_mode = W
        else:
            cost = cfg.c_base
            next_mode = 0

    return next_mode, r_avail, harvest, cost, overflow, started, aborted


def simulate_policy_v1(
    supply: np.ndarray,
    cfg: WorldConfigV1,
    policy_fn,
    *,
    extra_cost: np.ndarray | None = None,
    tail_frames: int = 125,
    compute_unclipped: bool = True,
) -> EpisodeResultV1:
    """Run live simulation (with real death cutoff) PLUS a truly independent unclipped full-run simulation."""
    T = len(supply)
    # --- Pass 1: Live simulation with real energy death ---
    mode = 0
    r_val = 0.0
    energy = cfg.e_init
    alive = True
    death_frame = None

    total_harvest = 0.0
    total_cost = 0.0
    total_extra_fee = 0.0
    total_overflow = 0.0
    startups = 0
    aborted_warmups = 0
    false_starts = 0
    active_frames = 0

    in_bout = False
    bout_net = 0.0

    cmds = np.zeros(T, dtype=np.int8)
    modes_pre = np.zeros(T, dtype=np.int16)
    r_pre = np.zeros(T, dtype=np.float32)
    alive_pre = np.zeros(T, dtype=bool)
    frame_delta_e = np.zeros(T, dtype=np.float32)

    for t in range(T):
        modes_pre[t] = mode
        r_pre[t] = r_val
        alive_pre[t] = alive
        inflow = float(supply[t])

        if t < cfg.start_frame:
            r_avail = r_val * (1.0 - cfg.r_leak) + inflow
            if r_avail > cfg.r_cap:
                r_avail = cfg.r_cap
            r_val = r_avail
            continue

        if not alive:
            r_avail = r_val * (1.0 - cfg.r_leak) + inflow
            if r_avail > cfg.r_cap:
                r_avail = cfg.r_cap
            r_val = r_avail
            continue

        cmd = 1 if int(policy_fn(t, mode, r_val)) else 0
        cmds[t] = cmd
        next_mode, next_r, harvest, cost, overflow, started, aborted = step_world_state_v1(
            mode, r_val, inflow, cmd, cfg
        )
        fee = float(extra_cost[t]) if extra_cost is not None else 0.0
        delta = harvest - cost - fee
        total_harvest += harvest
        total_cost += cost
        total_extra_fee += fee
        total_overflow += overflow
        if mode == cfg.warmup_frames and cmd == 1:
            active_frames += 1

        if started:
            startups += 1
            in_bout = True
            bout_net = delta
        elif in_bout:
            if cmd == 1:
                bout_net += delta
            else:
                if aborted:
                    aborted_warmups += 1
                if bout_net < 0.0:
                    false_starts += 1
                in_bout = False
                bout_net = 0.0

        energy += delta
        frame_delta_e[t] = delta
        if energy <= 0.0:
            alive = False
            death_frame = t
            if in_bout:
                if bout_net < 0.0:
                    false_starts += 1
                in_bout = False

        mode = next_mode
        r_val = next_r

    if in_bout and bout_net < 0.0:
        false_starts += 1

    eff_frames = max(1, T - cfg.start_frame)
    alive_frames = eff_frames if alive else max(0, (death_frame - cfg.start_frame + 1))
    tail_cut = max(cfg.start_frame, T - tail_frames)

    # --- Pass 2: Independent unclipped full-run ledger (never stops on death) ---
    if alive or not compute_unclipped:
        full_unclipped = float(energy - cfg.e_init)
        full_act_harv = float(total_harvest / active_frames) if active_frames > 0 else 0.0
        full_act_n = int(active_frames)
    else:
        u_mode = 0
        u_r = 0.0
        u_net = 0.0
        u_harv = 0.0
        u_act = 0
        for t in range(T):
            inflow = float(supply[t])
            if t < cfg.start_frame:
                u_r = min(cfg.r_cap, u_r * (1.0 - cfg.r_leak) + inflow)
                continue
            cmd = 1 if int(policy_fn(t, u_mode, u_r)) else 0
            was_active = (u_mode == cfg.warmup_frames and cmd == 1)
            u_mode, u_r, h, c, _, _, _ = step_world_state_v1(u_mode, u_r, inflow, cmd, cfg)
            fee = float(extra_cost[t]) if extra_cost is not None else 0.0
            u_net += h - c - fee
            if was_active:
                u_harv += h
                u_act += 1
        full_unclipped = float(u_net)
        full_act_harv = float(u_harv / u_act) if u_act > 0 else 0.0
        full_act_n = int(u_act)

    return EpisodeResultV1(
        net_energy=float(energy - cfg.e_init),
        alive=alive,
        death_frame=death_frame,
        alive_sec=round(float(alive_frames) * 0.04, 2),
        survival_frac=float(alive_frames) / float(eff_frames),
        total_harvest=float(total_harvest),
        total_cost=float(total_cost),
        total_extra_fee=float(total_extra_fee),
        total_overflow=float(total_overflow),
        startups=int(startups),
        false_starts=int(false_starts),
        aborted_warmups=int(aborted_warmups),
        active_frac=float(active_frames) / float(eff_frames),
        net_excl_tail5s=float(np.sum(frame_delta_e[cfg.start_frame:tail_cut])),
        net_tail5s_only=float(np.sum(frame_delta_e[tail_cut:T])),
        full_run_unclipped_net=full_unclipped,
        full_run_mean_active_harvest=full_act_harv,
        full_run_active_frames=full_act_n,
        cmds=cmds,
        modes_pre=modes_pre,
        r_pre=r_pre,
        alive_pre=alive_pre,
        frame_delta_e=frame_delta_e,
    )


def calibrate_c_run_from_train_sources(source_supply_lists: list[list[np.ndarray]], cfg: WorldConfigV1) -> float:
    """§59.2: Median across train sources of mean active-frame harvest along an unclipped always-on trajectory."""
    per_source_means = []
    for seg_list in source_supply_lists:
        seg_vals = []
        for sup in seg_list:
            res = simulate_policy_v1(sup, cfg, lambda t, m, r: 1)
            seg_vals.append(res.full_run_mean_active_harvest)
        per_source_means.append(float(np.mean(seg_vals)))
    return float(np.median(per_source_means))


@dataclass
class ApproxDPRef:
    """Audit-only future-visible approximate planning reference (quantized R grid, no energy-death state)."""
    r_grid: np.ndarray
    V: np.ndarray
    Q0: np.ndarray
    Q1: np.ndarray
    cfg: WorldConfigV1

    def advantage(self, t: int, mode: int, r_val: float) -> float:
        q1 = float(np.interp(r_val, self.r_grid, self.Q1[t, mode]))
        q0 = float(np.interp(r_val, self.r_grid, self.Q0[t, mode]))
        return q1 - q0

    def policy(self, t: int, mode: int, r_val: float) -> int:
        return 1 if self.advantage(t, mode, r_val) > 0.0 else 0


def solve_approx_dp_ref(supply: np.ndarray, cfg: WorldConfigV1, n_r: int = 26) -> ApproxDPRef:
    T = len(supply)
    W = cfg.warmup_frames
    r_grid = np.linspace(0.0, cfg.r_cap, n_r, dtype=np.float64)
    step_r = cfg.r_cap / float(n_r - 1)

    V = np.zeros((T + 1, W + 1, n_r), dtype=np.float64)
    Q0 = np.zeros((T, W + 1, n_r), dtype=np.float64)
    Q1 = np.zeros((T, W + 1, n_r), dtype=np.float64)

    def interp_row(v_next_row: np.ndarray, r_next: np.ndarray) -> np.ndarray:
        pos = np.clip(r_next / step_r, 0.0, n_r - 1.0 - 1e-12)
        lo = pos.astype(np.int64)
        frac = pos - lo
        return v_next_row[lo] * (1.0 - frac) + v_next_row[lo + 1] * frac

    next_warm_map = np.empty(W + 1, dtype=np.int64)
    next_warm_map[0] = W if W == 1 else (W - 1)
    for m in range(1, W):
        next_warm_map[m] = W if m == 1 else (m - 1)
    next_warm_map[W] = W

    for t in range(T - 1, -1, -1):
        inflow = float(supply[t])
        r_avail = np.minimum(cfg.r_cap, r_grid * (1.0 - cfg.r_leak) + inflow)
        harvest_act = np.minimum(r_avail, cfg.harvest_rate)
        r_after_act = r_avail - harvest_act

        v_next = V[t + 1]
        pos_av = np.clip(r_avail / step_r, 0.0, n_r - 1.0 - 1e-12)
        lo_av = pos_av.astype(np.int64)
        fr_av = pos_av - lo_av
        v_av_all = v_next[:, lo_av] * (1.0 - fr_av) + v_next[:, lo_av + 1] * fr_av

        pos_ac = np.clip(r_after_act / step_r, 0.0, n_r - 1.0 - 1e-12)
        lo_ac = pos_ac.astype(np.int64)
        fr_ac = pos_ac - lo_ac
        v_ac_w = v_next[W, lo_ac] * (1.0 - fr_ac) + v_next[W, lo_ac + 1] * fr_ac

        Q0[t] = -cfg.c_base + v_av_all[0]
        Q1[t, 0] = -(cfg.c_start + cfg.c_warm) + v_av_all[next_warm_map[0]]
        if W > 1:
            Q1[t, 1:W] = -cfg.c_warm + v_av_all[next_warm_map[1:W]]
        Q1[t, W] = (harvest_act - cfg.c_run) + v_ac_w

        V[t] = np.maximum(Q0[t], Q1[t])

    return ApproxDPRef(r_grid=r_grid, V=V, Q0=Q0, Q1=Q1, cfg=cfg)


def verify_approx_dp_accuracy(sample_supply_60s: np.ndarray, cfg: WorldConfigV1) -> dict:
    """§59.3: Short-sequence exact brute-force check + full 60s 26-vs-101 R-grid refinement check."""
    # 1) Exact brute-force over 14 scored frames (2^14 = 16,384 sequences) with W=3
    short_cfg = replace(cfg, warmup_frames=3, start_frame=0, e_init=1000.0)
    short_sup = sample_supply_60s[100:114].copy()
    best_bf = -1e18
    T_s = len(short_sup)
    for mask in range(1 << T_s):
        mode = 0
        r_val = 0.5
        tot = 0.0
        for t in range(T_s):
            cmd = (mask >> t) & 1
            mode, r_val, h, c, _, _, _ = step_world_state_v1(mode, r_val, float(short_sup[t]), cmd, short_cfg)
            tot += h - c
        if tot > best_bf:
            best_bf = tot

    def run_dp_from_r0(n_r: int) -> float:
        dp = solve_approx_dp_ref(short_sup, short_cfg, n_r=n_r)
        mode = 0
        r_val = 0.5
        tot = 0.0
        for t in range(T_s):
            cmd = dp.policy(t, mode, r_val)
            mode, r_val, h, c, _, _, _ = step_world_state_v1(mode, r_val, float(short_sup[t]), cmd, short_cfg)
            tot += h - c
        return float(tot)

    dp26_short = run_dp_from_r0(26)
    dp101_short = run_dp_from_r0(101)

    # 2) Full 60s recording grid refinement: n_r=26 vs n_r=101
    dp26_60 = solve_approx_dp_ref(sample_supply_60s, cfg, n_r=26)
    dp101_60 = solve_approx_dp_ref(sample_supply_60s, cfg, n_r=101)
    r26 = simulate_policy_v1(sample_supply_60s, cfg, dp26_60.policy)
    r101 = simulate_policy_v1(sample_supply_60s, cfg, dp101_60.policy)

    return {
        "brute_force_14f_exact_opt": round(float(best_bf), 6),
        "approx_dp_26_14f_realized": round(dp26_short, 6),
        "approx_dp_101_14f_realized": round(dp101_short, 6),
        "gap_bf_minus_dp26_14f": round(float(best_bf - dp26_short), 6),
        "gap_bf_minus_dp101_14f": round(float(best_bf - dp101_short), 6),
        "full_60s_dp26_net": round(r26.net_energy, 4),
        "full_60s_dp101_net": round(r101.net_energy, 4),
        "full_60s_abs_diff_26_vs_101": round(abs(r26.net_energy - r101.net_energy), 4),
    }


def fixed_window_start_net_labels(
    supply: np.ndarray,
    cfg: WorldConfigV1,
    active_frames: int = FIXED_OBS_ACTIVE_FRAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """§61.2: From the exact same IDLE body state (passive R trajectory), compare:
    (a) warm up W frames + actively harvest `active_frames` (21) frames, vs
    (b) rest for those exact (W + active_frames) frames.
    Tail frames with t + W + active_frames > T are marked invalid (NO zero-padding!).
    Returns (valid_mask (T,), net_diff (T,)).
    """
    T = len(supply)
    horizon = cfg.warmup_frames + active_frames
    # Compute passive IDLE reservoir trajectory r_idle[t] entering frame t
    r_idle = np.zeros(T, dtype=np.float64)
    r = 0.0
    for t in range(T):
        r_idle[t] = r
        r = min(cfg.r_cap, r * (1.0 - cfg.r_leak) + float(supply[t]))

    valid = np.zeros(T, dtype=bool)
    diff = np.zeros(T, dtype=np.float64)
    for t0 in range(cfg.start_frame, max(cfg.start_frame, T - horizon + 1)):
        # Branch 1: cmd=1 for W + active_frames from (mode=0, r=r_idle[t0])
        m1, r1, net1 = 0, float(r_idle[t0]), 0.0
        # Branch 0: cmd=0 for W + active_frames from identical (mode=0, r=r_idle[t0])
        m0, r0, net0 = 0, float(r_idle[t0]), 0.0
        for k in range(horizon):
            inf = float(supply[t0 + k])
            m1, r1, h1, c1, _, _, _ = step_world_state_v1(m1, r1, inf, 1, cfg)
            m0, r0, h0, c0, _, _, _ = step_world_state_v1(m0, r0, inf, 0, cfg)
            net1 += h1 - c1
            net0 += h0 - c0
        valid[t0] = True
        diff[t0] = net1 - net0
    return valid, diff
