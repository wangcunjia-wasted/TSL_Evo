"""Read-only streaming adapter for the full Stage 6 M2 + Stage 5C causal auditory chain.

Strictly enforces:
- Read-only access to D:/Python_Project/TSL models and code.
- Frame-by-frame strictly causal prediction & 5-frame delayed error delivery (never recomputed with updated weights).
- Identical observation shapes and missing-prediction conventions for online-ON and online-OFF runs.
- Parameterization limited to the two §57.3 plasticity scalars (lambda_scale, preview_prior_ratio).
"""

from collections import deque
from dataclasses import dataclass, replace
import os
from pathlib import Path
import sys
import time
import wave

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch

REAL_TSL_DIR = Path(__file__).resolve().parent
TSL_ROOT = REAL_TSL_DIR.parents[1] / "TSL"

for sub in (
    "experiments/hearing_benchmark_v1",
    "experiments/audio_fast_weights_v1",
    "experiments/audio_dual_shadow_v2",
    "experiments/audio_unseen_generalization_v1",
):
    p = str(TSL_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from balanced_frontend import INPUT_DIM, SPEC_DIM
from benchmark_core import FrozenModels
from models_proto_meta import penalty_vector
from run_stage5c_streaming import FIT_STAGES, silence_boundary
from stage5b_evaluation import FIRST_OUTPUT
from stream_benchmarks import HOP, Encoded, frontend
from streaming_stage5c import PreviewGate, ProgressiveShadow
from unseen_splits import DATA_ROOT, HORIZON, WARMUP


SR = 16000


def configure_deterministic() -> torch.device:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_wav_16k_mono(path: str | Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        nframes = w.getnframes()
        raw = w.readframes(nframes)
    if sr != SR or ch != 1 or sw != 2:
        raise ValueError(f"Expected 16kHz mono 16-bit PCM wav at {path}, got sr={sr}, ch={ch}, sw={sw}")
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


@dataclass(frozen=True)
class PlasticityParams:
    online: bool = True
    lambda_scale: float = 1.0
    preview_prior_ratio: float | None = None  # None -> keep frozen Stage 5C calibrated value


@dataclass
class EncodedStream:
    wave: np.ndarray              # float32 (N,)
    observations: np.ndarray      # float32 (T, 34) standardized raw frontend obs
    targets: np.ndarray           # float32 (T, 32) standardized 32-dim spectrum
    rms: np.ndarray               # float32 (T,) frontend rms with silence_boundary
    frame_ms: np.ndarray          # float64 (T,) raw causal mean-square amplitude per 40ms frame
    keys: np.ndarray              # float32 (T, 59) [34 obs, 24 M2 GRU hidden, 1 bias]
    m2_hidden: np.ndarray         # float32 (T, 24) M2 GRU hidden states
    prior: np.ndarray             # float64 (59, 32) frozen causal prior
    base_penalty: np.ndarray      # float64 (59,) base Stage 6 M2 ridge penalty vector
    encode_sec: float
    peak_vram_mb: float


@dataclass
class StreamTrace:
    issued_pred: np.ndarray       # float32 (T, 32) prediction issued AT frame t for t + HORIZON (0 before FIRST_OUTPUT)
    delivered_pred: np.ndarray    # float32 (T, 32) prediction issued AT t - HORIZON and delivered at t (0 when invalid)
    delivered_err: np.ndarray     # float32 (T, 32) target[t] - delivered_pred[t] (0 when invalid)
    delivered_mse: np.ndarray     # float32 (T,) mean(delivered_err^2) (0 when invalid)
    err_valid: np.ndarray         # bool (T,) True iff a causal prediction from t - HORIZON was delivered at t
    pred_valid: np.ndarray        # bool (T,) True iff an issued prediction exists at frame t (t >= FIRST_OUTPUT)
    readout_modes: list[str]      # len T: unissued / saved / prior / preview / offline_prior
    writes_count: int
    write_times: list[int]
    write_kinds: list[str]
    snapshots_count: int
    aborts_count: int
    preview_enable_count: int
    preview_revoke_count: int
    preview_frames: int
    delta_l2_final: float
    rollout_sec: float


class Stage6M2Chain:
    """Read-only loader and runner for Stage 6 M2 (Fold A, seed 20042) + Stage 5C."""

    def __init__(self, fold: str = "A", seed: int = 20042, arm: str = "M2", device: torch.device | None = None):
        self.device = device or configure_deterministic()
        self.fold = fold
        self.seed = seed
        self.arm = arm
        self.bank = FrozenModels(DATA_ROOT, TSL_ROOT / "checkpoints", self.device)
        self.adapter = self.bank.load6(fold, seed, arm)
        self.base_penalty = penalty_vector(self.adapter.regularizer.double(), 25, "fixed").cpu().numpy().astype(np.float64)
        self.gate = self.adapter.gate
        self.preview = self.adapter.preview

    @torch.inference_mode()
    def encode_wave(self, audio: np.ndarray) -> EncodedStream:
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        feat = frontend(audio, self.adapter.normalizer)
        T = len(feat.rms)
        obs = feat.observations.astype(np.float32)
        rms = silence_boundary(audio, feat.rms).astype(np.float32)

        # Exact causal frame mean-square amplitude aligned to frontend HOP=640 (40ms)
        usable = audio[:T * HOP].reshape(T, HOP).astype(np.float64)
        frame_ms = np.mean(usable * usable, axis=1)

        obs_t = torch.from_numpy(obs).unsqueeze(0).to(self.device)
        keys_t = self.adapter.encode(obs_t)[0]  # (T, 59)
        prior_t = self.adapter.prior(keys_t[:WARMUP].unsqueeze(0))[0]  # (59, 32)

        keys_np = keys_t.cpu().numpy().astype(np.float32)
        prior_np = prior_t.cpu().numpy().astype(np.float64)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
        else:
            peak_vram_mb = 0.0
        dt = time.perf_counter() - t0

        return EncodedStream(
            wave=audio.astype(np.float32),
            observations=obs,
            targets=obs[:, :SPEC_DIM].copy(),
            rms=rms,
            frame_ms=frame_ms,
            keys=keys_np,
            m2_hidden=keys_np[:, INPUT_DIM:-1].copy(),
            prior=prior_np,
            base_penalty=self.base_penalty.copy(),
            encode_sec=dt,
            peak_vram_mb=peak_vram_mb,
        )

    def rollout_causal(self, enc: EncodedStream, params: PlasticityParams = PlasticityParams()) -> StreamTrace:
        """Run exact frame-by-frame causal 5C rollout (or matched online-OFF rollout).

        Guarantees:
        - delivered_pred[t] is strictly the prediction returned at frame (t - HORIZON),
          never recomputed after subsequent writes/previews/revocations.
        - online=False uses identical output shapes, warmup FIRST_OUTPUT, and frozen prior.
        """
        t0 = time.perf_counter()
        T = len(enc.targets)
        issued_pred = np.zeros((T, SPEC_DIM), dtype=np.float32)
        delivered_pred = np.zeros((T, SPEC_DIM), dtype=np.float32)
        delivered_err = np.zeros((T, SPEC_DIM), dtype=np.float32)
        delivered_mse = np.zeros((T,), dtype=np.float32)
        err_valid = np.zeros((T,), dtype=bool)
        pred_valid = np.zeros((T,), dtype=bool)
        readout_modes: list[str] = ["unissued"] * T

        # Strictly causal ring buffer storing predictions ACTUALLY ISSUED at origin = t - HORIZON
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
            return StreamTrace(
                issued_pred=issued_pred,
                delivered_pred=delivered_pred,
                delivered_err=delivered_err,
                delivered_mse=delivered_mse,
                err_valid=err_valid,
                pred_valid=pred_valid,
                readout_modes=readout_modes,
                writes_count=0,
                write_times=[],
                write_kinds=[],
                snapshots_count=0,
                aborts_count=0,
                preview_enable_count=0,
                preview_revoke_count=0,
                preview_frames=0,
                delta_l2_final=0.0,
                rollout_sec=time.perf_counter() - t0,
            )

        if params.lambda_scale <= 0.0:
            raise ValueError(f"lambda_scale must be > 0, got {params.lambda_scale}")
        penalty = enc.base_penalty * float(params.lambda_scale)
        preview_cfg = self.preview
        if params.preview_prior_ratio is not None:
            preview_cfg = replace(self.preview, prior_ratio=float(params.preview_prior_ratio))

        model = ProgressiveShadow(
            enc.prior,
            penalty,
            HORIZON,
            self.gate,
            stages=FIT_STAGES,
            preview=preview_cfg,
            trim=False,
            archive=True,
        )
        cutoff = min(FIRST_OUTPUT, T)
        model.bootstrap(enc.keys, enc.targets, enc.rms, cutoff)

        for t in range(cutoff, T):
            # 1) Deliver prediction issued EXACTLY HORIZON frames ago BEFORE updating weights on target[t]
            if inflight and inflight[0][0] == t - HORIZON:
                _, p_old = inflight.popleft()
                delivered_pred[t] = p_old
                diff = enc.targets[t] - p_old
                delivered_err[t] = diff
                delivered_mse[t] = float(np.mean(diff * diff))
                err_valid[t] = True

            # 2) Consume target[t] inside ProgressiveShadow and emit causal prediction for t + HORIZON
            pred_now = np.asarray(model.step(t, enc.keys[t], enc.targets[t], float(enc.rms[t])), dtype=np.float32)
            issued_pred[t] = pred_now
            pred_valid[t] = True
            readout_modes[t] = str(model.readout)
            inflight.append((t, pred_now.copy()))

        prev_enables = sum(1 for _, kind in model.preview_events if kind == "enable")
        prev_revokes = sum(1 for _, kind in model.preview_events if kind == "revoke")
        prev_frames = sum(1 for m in readout_modes if m == "preview")
        delta_l2 = float(np.linalg.norm(model.saved.delta))

        return StreamTrace(
            issued_pred=issued_pred,
            delivered_pred=delivered_pred,
            delivered_err=delivered_err,
            delivered_mse=delivered_mse,
            err_valid=err_valid,
            pred_valid=pred_valid,
            readout_modes=readout_modes,
            writes_count=len(model.writes),
            write_times=[int(w.time) for w in model.writes],
            write_kinds=[str(w.kind) for w in model.writes],
            snapshots_count=len(model.snapshots),
            aborts_count=int(model.aborts),
            preview_enable_count=prev_enables,
            preview_revoke_count=prev_revokes,
            preview_frames=prev_frames,
            delta_l2_final=delta_l2,
            rollout_sec=time.perf_counter() - t0,
        )
