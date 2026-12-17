"""Shortcut-free audible features, matched-capacity short/long models, and instrumented 5C runner (§59-§61)."""

from collections import deque
from dataclasses import dataclass, replace
import time
import numpy as np
import torch
import torch.nn as nn

from tsl_stream import FIRST_OUTPUT, HORIZON, EncodedStream, PlasticityParams, Stage6M2Chain
from streaming_stage5c import ProgressiveShadow
from run_stage5c_streaming import FIT_STAGES
from balanced_frontend import SPEC_DIM


SHORT_WIN = 10   # Recent 10 frames (~464ms raw coverage with 64ms/40ms frontend + flux)
RAW_DIM = 12
BODY_DIM = 5
CHUNK_SIZE = 50  # Shared chunking path for both normal & fake-clear (§61.1)


@dataclass
class AudibleNorm:
    """Train-fold-only standardizer for raw audible features (12 dims)."""
    mean: np.ndarray  # (12,) float32
    std: np.ndarray   # (12,) float32

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


def raw_base_channels(obs34: np.ndarray, frame_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (log_ms (T,), spec10 (T, 10)) containing ONLY per-frame audible features (no EMA/supply)."""
    log_ms = np.log(np.maximum(np.asarray(frame_ms, dtype=np.float64), 0.0) + 1e-12).astype(np.float32)
    spec8 = obs34[:, :32].reshape(-1, 8, 4).mean(axis=2)
    spec10 = np.concatenate([spec8, obs34[:, 32:34]], axis=1).astype(np.float32)
    return log_ms, spec10


def build_long_audible_seq(obs34: np.ndarray, frame_ms: np.ndarray) -> np.ndarray:
    """Full causal 12-dim audible feature sequence: [log_ms, diff(log_ms) with diff[0]=0, spec8, obs32, obs33]."""
    log_ms, spec10 = raw_base_channels(obs34, frame_ms)
    diff = np.zeros_like(log_ms)
    if len(log_ms) > 1:
        diff[1:] = log_ms[1:] - log_ms[:-1]
    return np.concatenate([log_ms[:, None], diff[:, None], spec10], axis=1).astype(np.float32)


def build_short_audible_windows(obs34: np.ndarray, frame_ms: np.ndarray, win: int = SHORT_WIN) -> np.ndarray:
    """§61.1: Slice 10-frame window FIRST, THEN compute diff(log_ms) INSIDE the window with diff[0]=0.0.
    Returns (T, win, 12) float32; strictly identical in training and inference.
    """
    log_ms, spec10 = raw_base_channels(obs34, frame_ms)
    T = len(log_ms)
    # Pad prefix with first available value for log_ms? No: pad with zeros cleanly before t=0 (never scored since start_frame=15 >= win!)
    pad_log = np.zeros(T + win - 1, dtype=np.float32)
    pad_log[win - 1:] = log_ms
    win_log = np.lib.stride_tricks.sliding_window_view(pad_log, win, axis=0)  # (T, win)

    win_diff = np.zeros_like(win_log)
    win_diff[:, 1:] = win_log[:, 1:] - win_log[:, :-1]  # window-head diff strictly 0.0!

    pad_spec = np.zeros((T + win - 1, spec10.shape[1]), dtype=np.float32)
    pad_spec[win - 1:] = spec10
    win_spec = np.transpose(np.lib.stride_tricks.sliding_window_view(pad_spec, win, axis=0), (0, 2, 1))  # (T, win, 10)

    out = np.concatenate([win_log[:, :, None], win_diff[:, :, None], win_spec], axis=2)
    return np.ascontiguousarray(out, dtype=np.float32)


def build_vis_supply_seq(obs34: np.ndarray, s_raw: np.ndarray, supply: np.ndarray) -> np.ndarray:
    """Diagnostic visible-supply sequence (12 dims): [log1p(s_raw), supply, spec8, obs32, obs33]."""
    spec8 = obs34[:, :32].reshape(-1, 8, 4).mean(axis=2)
    f0 = np.log1p(np.maximum(s_raw, 0.0)).astype(np.float32)[:, None]
    f1 = np.asarray(supply, dtype=np.float32)[:, None]
    return np.concatenate([f0, f1, spec8, obs34[:, 32:34]], axis=1).astype(np.float32)


def build_short_generic_windows(seq: np.ndarray, win: int = SHORT_WIN) -> np.ndarray:
    T, D = seq.shape
    padded = np.zeros((T + win - 1, D), dtype=np.float32)
    padded[win - 1:] = seq
    out = np.lib.stride_tricks.sliding_window_view(padded, win, axis=0)
    return np.ascontiguousarray(np.transpose(out, (0, 2, 1)), dtype=np.float32)


def fit_audible_norm(seqs: list[np.ndarray], start_frame: int = 15) -> AudibleNorm:
    chunks = [s[start_frame:] for s in seqs if len(s) > start_frame]
    cat = np.concatenate(chunks, axis=0).astype(np.float64)
    mean = cat.mean(axis=0).astype(np.float32)
    std = np.maximum(cat.std(axis=0), 1e-4).astype(np.float32)
    return AudibleNorm(mean=mean, std=std)


class MatchedHistoryPolicyV1(nn.Module):
    """Exact same GRU+MLP architecture & parameter count for short_10f vs long_raw (NO M2)."""

    def __init__(self, in_dim: int = RAW_DIM, body_dim: int = BODY_DIM, hidden: int = 32):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + body_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

    def encode_chunked(self, x: torch.Tensor, *, clone_state: bool = False, chunk_size: int = CHUNK_SIZE) -> torch.Tensor:
        """§61.1: Unified chunked execution path for BOTH normal and fake_clear (differing ONLY in state clone)."""
        T = x.shape[1]
        h = None
        outs = []
        for s in range(0, T, chunk_size):
            out, h_next = self.gru(x[:, s:s + chunk_size, :], h)
            outs.append(out)
            h = h_next.clone() if clone_state else h_next
        return torch.cat(outs, dim=1)

    def encode_windows(self, x_win: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x_win)
        return out[:, -1, :]

    def score_from_hidden(self, h: torch.Tensor, body: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([h, body], dim=-1)).squeeze(-1)


class FiveCPolicyV1(nn.Module):
    """Same-shape, same-budget diagnostic policy for 5C-ON vs 5C-OFF (§59.3 & §60.2).

    Input per frame (100 dims): [audible(12), m2_hidden(24), issued_pred(32), delivered_err(32)] -> MLP/GRU + body(5).
    """

    def __init__(self, in_dim: int = 100, body_dim: int = BODY_DIM, hidden: int = 32):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + body_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

    def encode_chunked(self, x: torch.Tensor, *, clone_state: bool = False, chunk_size: int = CHUNK_SIZE) -> torch.Tensor:
        T = x.shape[1]
        h = None
        outs = []
        for s in range(0, T, chunk_size):
            out, h_next = self.gru(x[:, s:s + chunk_size, :], h)
            outs.append(out)
            h = h_next.clone() if clone_state else h_next
        return torch.cat(outs, dim=1)

    def score_from_hidden(self, h: torch.Tensor, body: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([h, body], dim=-1)).squeeze(-1)


class InstrumentedShadow(ProgressiveShadow):
    """Read-only subclass of original ProgressiveShadow adding exact per-frame operation counts
    and an optional surgical single-write block (`block_write_idx`) without altering default behavior.
    """

    def __init__(self, *args, block_write_idx: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.block_write_idx = block_write_idx
        self.seen_write_attempts = 0
        self.blocked_write_time: int | None = None
        self.preview_fit_times: list[int] = []

    def _commit(self, pairs, time_idx, name, trimmed=()):
        idx = self.seen_write_attempts
        self.seen_write_attempts += 1
        if self.block_write_idx is not None and idx == self.block_write_idx:
            # Surgically skip ONLY this single write attempt; leave saved weights untouched!
            self.blocked_write_time = int(time_idx)
            return
        super()._commit(pairs, time_idx, name, trimmed=trimmed)

    def _observe_preview(self, pair):
        before = self.trial.last_preview_fit if self.trial is not None else 0
        super()._observe_preview(pair)
        after = self.trial.last_preview_fit if self.trial is not None else 0
        if after != before:
            self.preview_fit_times.append(int(pair.arrived))


@dataclass
class InstrumentedTrace:
    issued_pred: np.ndarray          # (T, 32) float32
    delivered_pred: np.ndarray       # (T, 32) float32
    delivered_err: np.ndarray        # (T, 32) float32
    delivered_mse: np.ndarray        # (T,) float32
    err_valid: np.ndarray            # (T,) bool
    pred_valid: np.ndarray           # (T,) bool
    readout_modes: list[str]
    write_events_at: np.ndarray      # (T,) int16 formal writes committed at frame t
    preview_fits_at: np.ndarray      # (T,) int16 preview ridge solves executed at frame t
    writes_count: int
    write_times: list[int]
    snapshots_count: int
    aborts_count: int
    preview_fit_count: int
    preview_enable_count: int
    preview_revoke_count: int
    preview_frames: int
    blocked_write_time: int | None
    rollout_sec: float


def rollout_5c_instrumented(
    chain: Stage6M2Chain,
    enc: EncodedStream,
    params: PlasticityParams = PlasticityParams(),
    *,
    block_write_idx: int | None = None,
) -> InstrumentedTrace:
    t0 = time.perf_counter()
    T = len(enc.targets)
    issued_pred = np.zeros((T, SPEC_DIM), dtype=np.float32)
    delivered_pred = np.zeros((T, SPEC_DIM), dtype=np.float32)
    delivered_err = np.zeros((T, SPEC_DIM), dtype=np.float32)
    delivered_mse = np.zeros((T,), dtype=np.float32)
    err_valid = np.zeros((T,), dtype=bool)
    pred_valid = np.zeros((T,), dtype=bool)
    readout_modes = ["unissued"] * T
    write_events_at = np.zeros((T,), dtype=np.int16)
    preview_fits_at = np.zeros((T,), dtype=np.int16)
    inflight: deque[tuple[int, np.ndarray]] = deque(maxlen=HORIZON)

    if not params.online:
        for t in range(T):
            if inflight and inflight[0][0] == t - HORIZON:
                _, p_old = inflight.popleft()
                delivered_pred[t] = p_old
                diff = enc.targets[t] - p_old
                delivered_err[t] = diff
                delivered_mse[t] = float(np.mean(diff * diff))
                err_valid[t] = True
            if t >= FIRST_OUTPUT:
                pred_now = (enc.keys[t] @ enc.prior).astype(np.float32)
                issued_pred[t] = pred_now
                pred_valid[t] = True
                readout_modes[t] = "offline_prior"
                inflight.append((t, pred_now))
        return InstrumentedTrace(
            issued_pred=issued_pred,
            delivered_pred=delivered_pred,
            delivered_err=delivered_err,
            delivered_mse=delivered_mse,
            err_valid=err_valid,
            pred_valid=pred_valid,
            readout_modes=readout_modes,
            write_events_at=write_events_at,
            preview_fits_at=preview_fits_at,
            writes_count=0,
            write_times=[],
            snapshots_count=0,
            aborts_count=0,
            preview_fit_count=0,
            preview_enable_count=0,
            preview_revoke_count=0,
            preview_frames=0,
            blocked_write_time=None,
            rollout_sec=time.perf_counter() - t0,
        )

    penalty = enc.base_penalty * float(params.lambda_scale)
    preview_cfg = chain.preview
    if params.preview_prior_ratio is not None:
        preview_cfg = replace(chain.preview, prior_ratio=float(params.preview_prior_ratio))

    model = InstrumentedShadow(
        enc.prior,
        penalty,
        HORIZON,
        chain.gate,
        stages=FIT_STAGES,
        preview=preview_cfg,
        trim=False,
        archive=True,
        block_write_idx=block_write_idx,
    )
    cutoff = min(FIRST_OUTPUT, T)
    model.bootstrap(enc.keys, enc.targets, enc.rms, cutoff)

    for t in range(cutoff, T):
        if inflight and inflight[0][0] == t - HORIZON:
            _, p_old = inflight.popleft()
            delivered_pred[t] = p_old
            diff = enc.targets[t] - p_old
            delivered_err[t] = diff
            delivered_mse[t] = float(np.mean(diff * diff))
            err_valid[t] = True
        pred_now = np.asarray(model.step(t, enc.keys[t], enc.targets[t], float(enc.rms[t])), dtype=np.float32)
        issued_pred[t] = pred_now
        pred_valid[t] = True
        readout_modes[t] = str(model.readout)
        inflight.append((t, pred_now.copy()))

    for w in model.writes:
        if 0 <= w.time < T:
            write_events_at[w.time] += 1
    for pt in model.preview_fit_times:
        if 0 <= pt < T:
            preview_fits_at[pt] += 1

    return InstrumentedTrace(
        issued_pred=issued_pred,
        delivered_pred=delivered_pred,
        delivered_err=delivered_err,
        delivered_mse=delivered_mse,
        err_valid=err_valid,
        pred_valid=pred_valid,
        readout_modes=readout_modes,
        write_events_at=write_events_at,
        preview_fits_at=preview_fits_at,
        writes_count=len(model.writes),
        write_times=[int(w.time) for w in model.writes],
        snapshots_count=len(model.snapshots),
        aborts_count=int(model.aborts),
        preview_fit_count=len(model.preview_fit_times),
        preview_enable_count=sum(1 for _, k in model.preview_events if k == "enable"),
        preview_revoke_count=sum(1 for _, k in model.preview_events if k == "revoke"),
        preview_frames=sum(1 for m in readout_modes if m == "preview"),
        blocked_write_time=model.blocked_write_time,
        rollout_sec=time.perf_counter() - t0,
    )
