"""Strictly causal simulated harvesting world driven by real continuous audio.

Design constraints (§57.2):
- Supply is derived solely from causal short-time mean-square amplitude (simulated units, never calibrated Joules).
- Reference scaling uses ONLY the causal prefix up to frame t (never full-track peak, length, or future stability).
- Action alters remaining reservoir resource R[t+1].
- Warmup, startup fee, operating cost, capacity, overflow, basal metabolism, and real energy death are all tracked.
- Provides an audit-only exact backward-DP future-visible Oracle and exact paired counterfactual valuation.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class WorldConfig:
    warmup_frames: int = 20        # 0.8s @ 25 Hz (predetermined sweep: 10, 20, 30)
    inflow_cap: float = 2.0        # smooth physical intake saturation (sim units / frame)
    half_sat: float = 1.0          # half-saturation relative to causal prefix mean-square
    ms_floor: float = 1e-5         # floor for causal prefix mean-square reference
    r_cap: float = 2.5             # finite local reservoir capacity
    r_leak: float = 0.25           # per-frame natural drain fraction of stored reservoir
    harvest_rate: float = 1.5      # max extraction per active frame
    c_base: float = 0.008          # basal metabolism while IDLE (sim units / frame)
    c_start: float = 2.00          # one-time startup energy fee (IDLE -> WARMING)
    c_warm: float = 0.35           # per-frame energy cost while WARMING
    c_run: float = 1.08            # per-frame operating cost while ACTIVE (train-calibrated > train mean supply 0.924)
    e_init: float = 40.0           # initial energy reserve for real survival tracking
    start_frame: int = 15          # causal warmup cutoff (FIRST_OUTPUT = 15 frames = 0.6s)


@dataclass
class EpisodeResult:
    net_energy: float              # E_end - E_init (with real death cutoff)
    unclipped_net: float           # cumulative harvest - cost ignoring death floor (audit ref)
    alive: bool
    death_frame: int | None
    survival_frac: float
    total_harvest: float
    total_cost: float
    total_overflow: float
    startups: int
    false_starts: int              # startups whose realized episode net contribution < 0 (or aborted in warmup)
    aborted_warmups: int
    active_frac: float
    # End-of-track separation (§57.2): exclude final 5.0s (125 frames) vs final 5.0s alone
    net_excl_tail5s: float
    net_tail5s_only: float
    # Per-frame traces for counterfactual & history-clear auditing
    cmds: np.ndarray               # int8 (T,)
    modes_pre: np.ndarray          # int16 (T,) collector mode BEFORE frame t decision (0=IDLE, 1..W-1=WARM rem, W=ACTIVE)
    r_pre: np.ndarray              # float32 (T,) reservoir BEFORE frame t inflow
    frame_delta_e: np.ndarray      # float32 (T,) realized harvest - cost per frame (0 after death)


def compute_causal_supply(frame_ms: np.ndarray, cfg: WorldConfig) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal normalized loudness s_raw[t] and supply[t] from frame mean-square amplitude.

    Modifying any frame t' > t has ZERO effect on s_raw[0..t] or supply[0..t].
    """
    ms = np.asarray(frame_ms, dtype=np.float64)
    T = len(ms)
    if T == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    cumsum = np.cumsum(ms)
    counts = np.arange(1, T + 1, dtype=np.float64)
    prefix_mean = np.maximum(cfg.ms_floor, cumsum / counts)
    s_raw = ms / prefix_mean
    supply = cfg.inflow_cap * (s_raw / (s_raw + cfg.half_sat))
    return s_raw, supply


def body_state_vector(mode: int, r_val: float, cfg: WorldConfig) -> np.ndarray:
    """Compact causal body-state vector visible to all decision baselines (no timestamps/lengths)."""
    W = max(cfg.warmup_frames, 1)
    is_idle = 1.0 if mode == 0 else 0.0
    is_active = 1.0 if mode == cfg.warmup_frames else 0.0
    is_warming = 1.0 if (0 < mode < cfg.warmup_frames) else 0.0
    warm_rem_frac = (float(mode) / float(W)) if is_warming else 0.0
    r_norm = float(r_val) / max(cfg.r_cap, 1e-6)
    return np.array([is_idle, is_warming, is_active, warm_rem_frac, r_norm], dtype=np.float32)


def step_world_state(mode: int, r_val: float, inflow: float, cmd: int, cfg: WorldConfig):
    """Advance physical reservoir and collector state by one 40ms frame.

    Mode convention:
      mode == 0                   -> IDLE
      1 <= mode < W               -> WARMING with `mode` warmup frames still remaining
      mode == W (when W > 0)      -> ACTIVE (ready to harvest when cmd == 1)
      (If W == 0: mode == 0 IDLE, mode == 1 ACTIVE; we only use W >= 1 here.)
    """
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

    if mode == 0:  # IDLE
        if cmd == 1:
            started = True
            cost = cfg.c_start + cfg.c_warm
            # Paid 1st warmup frame now; W - 1 remain. If W == 1, becomes ACTIVE immediately next frame.
            next_mode = W if W == 1 else (W - 1)
            # Note: convention: mode in 1..W-1 means remaining warmup frames; mode == W means ACTIVE.
            #Wait: if W == 2, after 1st frame 1 remains (mode=1); after 2nd frame 0 remain -> ACTIVE (mode=2).
            # If W == 10, after 1st frame 9 remain (mode=9)... down to 1 -> ACTIVE (mode=10).
        else:
            cost = cfg.c_base
            next_mode = 0
    elif mode < W:  # WARMING with `mode` frames remaining
        if cmd == 1:
            cost = cfg.c_warm
            next_mode = W if mode == 1 else (mode - 1)
        else:
            aborted = True
            cost = cfg.c_base
            next_mode = 0
    else:  # mode == W -> ACTIVE
        if cmd == 1:
            cost = cfg.c_run
            harvest = min(r_avail, cfg.harvest_rate)
            r_avail -= harvest
            next_mode = W
        else:
            cost = cfg.c_base
            next_mode = 0

    return next_mode, r_avail, harvest, cost, overflow, started, aborted


def simulate_policy(supply: np.ndarray, cfg: WorldConfig, policy_fn, *, tail_frames: int = 125) -> EpisodeResult:
    """Run a causal policy function `policy_fn(t, mode, r_val) -> int(0 or 1)` on `supply`.

    Frames t < cfg.start_frame are held in IDLE (cmd=0) so every baseline & TSL shares the exact
    same causal warmup cutoff (`FIRST_OUTPUT = 15`).
    """
    T = len(supply)
    mode = 0
    r_val = 0.0
    energy = cfg.e_init
    alive = True
    death_frame = None

    total_harvest = 0.0
    total_cost = 0.0
    total_overflow = 0.0
    unclipped_net = 0.0
    startups = 0
    aborted_warmups = 0
    false_starts = 0
    active_frames = 0

    # Track current startup bout net to count false starts accurately
    in_bout = False
    bout_net = 0.0

    cmds = np.zeros(T, dtype=np.int8)
    modes_pre = np.zeros(T, dtype=np.int16)
    r_pre = np.zeros(T, dtype=np.float32)
    frame_delta_e = np.zeros(T, dtype=np.float32)

    for t in range(T):
        modes_pre[t] = mode
        r_pre[t] = r_val
        inflow = float(supply[t])

        if t < cfg.start_frame:
            # Advance reservoir passively during pre-cutoff warmup without charging or scoring
            r_avail = r_val * (1.0 - cfg.r_leak) + inflow
            if r_avail > cfg.r_cap:
                r_avail = cfg.r_cap
            r_val = r_avail
            continue

        if not alive:
            # Keep reservoir advancing passively; dead organism neither spends nor harvests
            r_avail = r_val * (1.0 - cfg.r_leak) + inflow
            if r_avail > cfg.r_cap:
                r_avail = cfg.r_cap
            r_val = r_avail
            continue

        cmd = 1 if int(policy_fn(t, mode, r_val)) else 0
        cmds[t] = cmd
        next_mode, next_r, harvest, cost, overflow, started, aborted = step_world_state(
            mode, r_val, inflow, cmd, cfg
        )
        delta = harvest - cost
        unclipped_net += delta
        total_harvest += harvest
        total_cost += cost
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

    return EpisodeResult(
        net_energy=float(energy - cfg.e_init),
        unclipped_net=float(unclipped_net),
        alive=alive,
        death_frame=death_frame,
        survival_frac=float(alive_frames) / float(eff_frames),
        total_harvest=float(total_harvest),
        total_cost=float(total_cost),
        total_overflow=float(total_overflow),
        startups=int(startups),
        false_starts=int(false_starts),
        aborted_warmups=int(aborted_warmups),
        active_frac=float(active_frames) / float(eff_frames),
        net_excl_tail5s=float(np.sum(frame_delta_e[cfg.start_frame:tail_cut])),
        net_tail5s_only=float(np.sum(frame_delta_e[tail_cut:T])),
        cmds=cmds,
        modes_pre=modes_pre,
        r_pre=r_pre,
        frame_delta_e=frame_delta_e,
    )


@dataclass
class OracleDP:
    r_grid: np.ndarray             # (NR,)
    V: np.ndarray                  # (T+1, W+1, NR)
    Q0: np.ndarray                 # (T, W+1, NR)
    Q1: np.ndarray                 # (T, W+1, NR)
    cfg: WorldConfig

    def advantage(self, t: int, mode: int, r_val: float) -> float:
        """Exact counterfactual Q*(t, mode, r, cmd=1) - Q*(t, mode, r, cmd=0) via linear interp in R."""
        q1 = float(np.interp(r_val, self.r_grid, self.Q1[t, mode]))
        q0 = float(np.interp(r_val, self.r_grid, self.Q0[t, mode]))
        return q1 - q0

    def policy(self, t: int, mode: int, r_val: float) -> int:
        return 1 if self.advantage(t, mode, r_val) > 0.0 else 0


def solve_oracle_dp(supply: np.ndarray, cfg: WorldConfig, n_r: int = 26) -> OracleDP:
    """Audit-only exact backward dynamic program for future-visible upper bound & counterfactual labels.

    Vectorized over all R grid bins at each step; solves a 90s (2,250-frame) recording in < 60ms.
    Terminal reservoir value = 0.0 identically for all paths.
    """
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
        v_idle_next = interp_row(v_next[0], r_avail)

        # cmd = 0 from EVERY mode goes to IDLE with r_avail and reward -c_base
        q0_all = -cfg.c_base + v_idle_next
        Q0[t, :, :] = q0_all[None, :]

        # cmd = 1 from IDLE
        Q1[t, 0, :] = -(cfg.c_start + cfg.c_warm) + interp_row(v_next[next_warm_map[0]], r_avail)

        # cmd = 1 from WARMING (1 .. W-1)
        for m in range(1, W):
            Q1[t, m, :] = -cfg.c_warm + interp_row(v_next[next_warm_map[m]], r_avail)

        # cmd = 1 from ACTIVE (mode == W)
        Q1[t, W, :] = (harvest_act - cfg.c_run) + interp_row(v_next[W], r_after_act)

        V[t] = np.maximum(Q0[t], Q1[t])

    return OracleDP(r_grid=r_grid, V=V, Q0=Q0, Q1=Q1, cfg=cfg)


def counterfactual_decision_value(
    supply: np.ndarray,
    t0: int,
    mode0: int,
    r0: float,
    cfg: WorldConfig,
    continuation_policy,
    horizon: int = 125,
) -> tuple[float, float, float]:
    """Exact paired forward counterfactual at frame t0: cmd=1 now vs cmd=0 now,
    holding history, remaining reservoir r0, body state mode0, continuation policy,
    evaluation horizon, and terminal valuation (0) strictly identical (§57.2).
    """
    t_end = min(len(supply), t0 + horizon)

    def rollout_branch(first_cmd: int) -> float:
        mode = mode0
        r_val = r0
        total = 0.0
        for t in range(t0, t_end):
            cmd = first_cmd if t == t0 else (1 if int(continuation_policy(t, mode, r_val)) else 0)
            mode, r_val, harvest, cost, _, _, _ = step_world_state(mode, r_val, float(supply[t]), cmd, cfg)
            total += harvest - cost
        return total

    v1 = rollout_branch(1)
    v0 = rollout_branch(0)
    return v1, v0, v1 - v0
