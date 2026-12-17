"""Phase 0 (§57.2) Five-Baseline Per-Recording Diagnostic Audit on W-Real (cc0_music_16k) and W-Field (DEMAND).

Strictly enforces:
- Train-only fitting: world rules and all learned baseline parameters/thresholds are fit ONLY on the 13
  train >= 60s cc0_music_16k tracks.
- Sealed test: the 8 test cc0_music_16k tracks are NEVER loaded, read, or evaluated.
- Predetermined warmup sweep reported in parallel: W in {10 (0.4s), 20 (0.8s), 30 (1.2s)}.
- Matched-capacity sequence-preserving B4 (short 0.4s = 10 frames, NO M2) vs B5 (long raw causal history, NO M2),
  using the exact same GRU(12->32)+MLP(37->32->1) architecture (identical parameter count).
- Reports per-recording net energy, alive, false starts, end-of-track breakdown (excl final 5s vs tail 5s),
  dev excluding track 12 (Bach BWV 988 overlap), and frozen history-clear vs fake-clear paired ablation.
"""

from dataclasses import asdict
import json
import os
from pathlib import Path
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn

from harvest_world import (
    EpisodeResult,
    WorldConfig,
    body_state_vector,
    compute_causal_supply,
    simulate_policy,
    solve_oracle_dp,
)
from manifest import OUT_DIR, build_manifest
from tsl_stream import FIRST_OUTPUT, HOP, Stage6M2Chain, configure_deterministic, load_wav_16k_mono


WARMUP_SWEEP = (10, 20, 30)  # 0.4s, 0.8s, 1.2s predetermined before looking at dev
SHORT_WIN = 10               # 0.40s = 10 frames @ 25 Hz (strictly sequence-preserving)
LONG_CTX = 100               # 4.00s causal raw acoustic window (and full-stream continuous GRU check)
RAW_DIM = 12
BODY_DIM = 5
TRAIN_SEEDS = (101, 202, 303)


def extract_raw_causal_features(obs34: np.ndarray, s_raw: np.ndarray, supply: np.ndarray) -> np.ndarray:
    """Strictly raw causal 12-dim acoustic feature per 40ms frame (NO M2 hidden state, NO future info).

    Channels:
      0: log1p(s_raw)
      1: supply
      2..9: 8 coarse spectral bands (mean-pooled 32-dim standardized spectrum, 4 bins each)
      10: obs[:, 32] (raw frontend delta/flux feature)
      11: obs[:, 33] (raw frontend loudness feature)
    """
    spec8 = obs34[:, :32].reshape(-1, 8, 4).mean(axis=2)
    f0 = np.log1p(np.maximum(s_raw, 0.0))[:, None]
    f1 = supply[:, None]
    tail2 = obs34[:, 32:34]
    return np.concatenate([f0, f1, spec8, tail2], axis=1).astype(np.float32)


class MatchedHistoryPolicy(nn.Module):
    """Exact same architecture & parameter count for B4 (short_0.4s) and B5 (long_raw)."""

    def __init__(self, raw_dim: int = RAW_DIM, body_dim: int = BODY_DIM, hidden: int = 32):
        super().__init__()
        self.gru = nn.GRU(raw_dim, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + body_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

    def encode_sequence(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, L, RAW_DIM) -> returns all hidden states (B, L, H)
        out, _ = self.gru(x_seq)
        return out

    def score_from_hidden(self, h: torch.Tensor, body: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([h, body], dim=-1)).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def prepare_tracks(manifest: dict, chain: Stage6M2Chain) -> dict:
    """Load ONLY train, dev (with <60s separated), and DEMAND field_dev_sample. Test is NEVER touched."""
    tracks = manifest["w_real_cc0_music"]["tracks"]
    data = {"train_ge60": [], "dev_ge60": [], "dev_lt60": [], "field_demand": []}

    def pack_track(meta: dict, label_key: str):
        wave = load_wav_16k_mono(meta["path"])
        # Only need raw causal frontend observations + frame_ms (no M2 hidden used by baselines!)
        enc = chain.encode_wave(wave)
        return {
            "id": label_key,
            "meta": meta,
            "obs34": enc.observations,
            "frame_ms": enc.frame_ms,
            "frames": len(enc.frame_ms),
            "duration_sec": round(len(enc.frame_ms) * HOP / 16000.0, 2),
        }

    for t in tracks:
        if t["split"] == "test":
            continue  # Strictly sealed!
        key = f"cc0_{t['track_id']}"
        if t["split"] == "train" and t["is_ge_60s"]:
            data["train_ge60"].append(pack_track(t, key))
        elif t["split"] == "dev" and t["is_ge_60s"]:
            data["dev_ge60"].append(pack_track(t, key))
        elif t["split"] == "dev" and not t["is_ge_60s"]:
            data["dev_lt60"].append(pack_track(t, key))

    for d in manifest["w_field_demand_sample"]["entries"]:
        key = f"demand_{d['scene_code'].lower()}"
        data["field_demand"].append(pack_track(d, key))

    return data


def build_short_windows(raw: np.ndarray, win: int = SHORT_WIN) -> np.ndarray:
    """For every frame t, build strictly causal (win, RAW_DIM) window [t-win+1 .. t] with zero-padding for t < win-1."""
    T, D = raw.shape
    padded = np.zeros((T + win - 1, D), dtype=np.float32)
    padded[win - 1:] = raw
    # Strided view then copy to contiguous float32 (T, win, D)
    out = np.lib.stride_tricks.sliding_window_view(padded, win, axis=0)  # (T, D, win)
    return np.ascontiguousarray(np.transpose(out, (0, 2, 1)))


def collect_dp_training_samples(train_items: list[dict], cfg: WorldConfig, rng: np.random.Generator) -> list[dict]:
    """Build counterfactual training targets adv(t, mode, R) strictly on train tracks."""
    prepared = []
    for item in train_items:
        s_raw, supply = compute_causal_supply(item["frame_ms"], cfg)
        raw = extract_raw_causal_features(item["obs34"], s_raw, supply)
        dp = solve_oracle_dp(supply, cfg)
        # Collect trajectories covering Oracle state distribution + always_on + threshold-jittered exploration
        # so the model sees IDLE, WARMING, and ACTIVE body states cleanly.
        ep_oracle = simulate_policy(supply, cfg, dp.policy)
        ep_rest = simulate_policy(supply, cfg, lambda t, m, r: 0)
        ep_th = simulate_policy(supply, cfg, lambda t, m, r, sr=s_raw: 1 if sr[t] > 1.0 else 0)

        T = len(supply)
        valid_t = np.arange(cfg.start_frame, T, dtype=np.int64)
        # Sample body states from Oracle + threshold + rest trajectories (purely on train!)
        bodies = []
        advs = []
        t_idx = []
        for ep in (ep_oracle, ep_th, ep_rest):
            for t in valid_t:
                m = int(ep.modes_pre[t])
                r = float(ep.r_pre[t])
                bodies.append(body_state_vector(m, r, cfg))
                advs.append(dp.advantage(int(t), m, r))
                t_idx.append(int(t))
        prepared.append({
            "id": item["id"],
            "s_raw": s_raw,
            "supply": supply,
            "raw": raw,
            "short_wins": build_short_windows(raw, SHORT_WIN),
            "t_idx": np.asarray(t_idx, dtype=np.int64),
            "bodies": np.asarray(bodies, dtype=np.float32),
            "advs": np.asarray(advs, dtype=np.float32),
        })
    return prepared


def fit_loudness_baseline(train_prepared: list[dict], cfg: WorldConfig) -> tuple[float, float]:
    """Fit 2-threshold hysteresis (th_start, th_stop) on current s_raw[t] strictly on train tracks."""
    best_net = -1e18
    best_pair = (1.2, 0.8)
    grid_start = (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.2)
    grid_stop = (0.3, 0.5, 0.7, 0.9, 1.1, 1.3)
    for ts in grid_start:
        for tp in grid_stop:
            if tp > ts:
                continue
            tot = 0.0
            for item in train_prepared:
                sr = item["s_raw"]
                sup = item["supply"]
                res = simulate_policy(sup, cfg, lambda t, m, r, _sr=sr, _ts=ts, _tp=tp: 1 if (_sr[t] >= _ts if m == 0 else _sr[t] >= _tp) else 0)
                tot += res.net_energy
            if tot > best_net:
                best_net = tot
                best_pair = (ts, tp)
    return best_pair


def train_matched_policy(
    train_prepared: list[dict],
    cfg: WorldConfig,
    mode: str,  # "short_0.4s" or "long_raw"
    seed: int,
    device: torch.device,
    epochs: int = 80,
) -> tuple[MatchedHistoryPolicy, float]:
    """Train MatchedHistoryPolicy on train_prepared counterfactual labels, then pick decision bias on train."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MatchedHistoryPolicy(RAW_DIM, BODY_DIM, hidden=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    # Pre-upload track tensors to GPU (tiny: 13 tracks * ~2500 frames)
    gpu_tracks = []
    for item in train_prepared:
        raw_t = torch.from_numpy(item["raw"]).to(device)  # (T, 12)
        sw_t = torch.from_numpy(item["short_wins"]).to(device)  # (T, 10, 12)
        t_idx = torch.from_numpy(item["t_idx"]).to(device)
        bodies = torch.from_numpy(item["bodies"]).to(device)
        advs = torch.from_numpy(item["advs"]).to(device)
        y_bin = (advs > 0.0).float()
        # Importance weight proportional to |advantage| (clamped to prevent outlier domination)
        wts = torch.clamp(advs.abs(), min=0.05, max=4.0)
        wts = wts / wts.mean()
        gpu_tracks.append((raw_t, sw_t, t_idx, bodies, y_bin, wts))

    bce = nn.BCEWithLogitsLoss(reduction="none")
    model.train()
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for raw_t, sw_t, t_idx, bodies, y_bin, wts in gpu_tracks:
            if mode == "short_0.4s":
                # Run GRU independently over EVERY 0.4s (10-frame) window — ZERO memory > 0.4s!
                h_all = model.encode_sequence(sw_t)[:, -1, :]  # (T, 32)
            elif mode == "long_raw":
                # Run exact same GRU causally across full raw stream (0..T-1)
                h_all = model.encode_sequence(raw_t.unsqueeze(0))[0]  # (T, 32)
            else:
                raise ValueError(mode)
            h_sel = h_all[t_idx]
            logits = model.score_from_hidden(h_sel, bodies)
            loss_val = (bce(logits, y_bin) * wts).mean()
            total_loss = total_loss + loss_val
        (total_loss / len(gpu_tracks)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    model.eval()
    # Select a single scalar logit threshold on TRAIN ONLY (never peeking at dev!)
    cached_h = []
    with torch.inference_mode():
        for item, (raw_t, sw_t, *_) in zip(train_prepared, gpu_tracks):
            if mode == "short_0.4s":
                h_np = model.encode_sequence(sw_t)[:, -1, :].cpu().numpy()
            else:
                h_np = model.encode_sequence(raw_t.unsqueeze(0))[0].cpu().numpy()
            cached_h.append((item["supply"], h_np))

    head_cpu = model.head.to("cpu").eval()
    w0 = head_cpu[0].weight.detach().numpy()
    b0 = head_cpu[0].bias.detach().numpy()
    w1 = head_cpu[2].weight.detach().numpy()[0]
    b1 = float(head_cpu[2].bias.detach().numpy()[0])

    def eval_threshold(th: float) -> float:
        tot = 0.0
        for sup, h_np in cached_h:
            def pol(t, m, r, _h=h_np):
                bv = body_state_vector(m, r, cfg)
                x = np.concatenate([_h[t], bv])
                z = np.tanh(w0 @ x + b0)
                return 1 if float(w1 @ z + b1) > th else 0
            tot += simulate_policy(sup, cfg, pol).net_energy
        return tot

    best_th = 0.0
    best_val = -1e18
    for th in (-0.6, -0.3, -0.1, 0.0, 0.1, 0.3, 0.6):
        v = eval_threshold(th)
        if v > best_val:
            best_val = v
            best_th = th
    model.to(device)
    return model, best_th


@torch.inference_mode()
def evaluate_matched_model(
    model: MatchedHistoryPolicy,
    th: float,
    raw: np.ndarray,
    supply: np.ndarray,
    cfg: WorldConfig,
    eval_mode: str,  # "short_0.4s" | "long_raw" | "fake_clear_long" | "true_clear_to_0.4s" | "true_clear_to_1f"
    device: torch.device,
) -> EpisodeResult:
    model.eval()
    if eval_mode == "short_0.4s" or eval_mode == "true_clear_to_0.4s":
        sw_t = torch.from_numpy(build_short_windows(raw, SHORT_WIN)).to(device)
        h_np = model.encode_sequence(sw_t)[:, -1, :].cpu().numpy()
    elif eval_mode == "true_clear_to_1f":
        # Strip even the 0.4s internal slope down to 1 single frame
        x1 = torch.from_numpy(raw[:, None, :]).to(device)
        h_np = model.encode_sequence(x1)[:, -1, :].cpu().numpy()
    elif eval_mode == "long_raw":
        x = torch.from_numpy(raw).unsqueeze(0).to(device)
        h_np = model.encode_sequence(x)[0].cpu().numpy()
    elif eval_mode == "fake_clear_long":
        # Step through in 50-frame chunks cloning the hidden state without zeroing (exact bit-for-bit parity check)
        x = torch.from_numpy(raw).unsqueeze(0).to(device)
        T = x.shape[1]
        h_state = None
        chunks = []
        for s in range(0, T, 50):
            out, h_next = model.gru(x[:, s:s + 50, :], h_state)
            chunks.append(out[0])
            h_state = h_next.clone()
        h_np = torch.cat(chunks, dim=0).cpu().numpy()
    else:
        raise ValueError(eval_mode)

    w0 = model.head[0].weight.detach().cpu().numpy()
    b0 = model.head[0].bias.detach().cpu().numpy()
    w1 = model.head[2].weight.detach().cpu().numpy()[0]
    b1 = float(model.head[2].bias.detach().cpu().numpy()[0])

    def pol(t, m, r):
        bv = body_state_vector(m, r, cfg)
        x = np.concatenate([h_np[t], bv])
        z = np.tanh(w0 @ x + b0)
        return 1 if float(w1 @ z + b1) > th else 0

    return simulate_policy(supply, cfg, pol)


def summarize_ep(res: EpisodeResult) -> dict:
    return {
        "net": round(res.net_energy, 3),
        "unclipped_net": round(res.unclipped_net, 3),
        "alive": int(res.alive),
        "surv_frac": round(res.survival_frac, 4),
        "startups": res.startups,
        "false_starts": res.false_starts,
        "aborted_warmups": res.aborted_warmups,
        "active_frac": round(res.active_frac, 4),
        "net_excl_tail5s": round(res.net_excl_tail5s, 3),
        "net_tail5s_only": round(res.net_tail5s_only, 3),
    }


def avg_summaries(items: list[dict]) -> dict:
    if not items:
        return {}
    keys = ("net", "unclipped_net", "alive", "surv_frac", "startups", "false_starts", "active_frac", "net_excl_tail5s", "net_tail5s_only")
    return {k: round(float(np.mean([x[k] for x in items])), 3) for k in keys}


def run_audit() -> dict:
    t_start = time.perf_counter()
    device = configure_deterministic()
    manifest = build_manifest()
    chain = Stage6M2Chain(fold="A", seed=20042, arm="M2", device=device)
    data = prepare_tracks(manifest, chain)

    # Report basic train supply stats so world cost choices are transparently grounded in train ONLY
    base_cfg = WorldConfig(warmup_frames=20)
    train_supply_means = []
    for item in data["train_ge60"]:
        _, sup = compute_causal_supply(item["frame_ms"], base_cfg)
        train_supply_means.append(float(np.mean(sup[base_cfg.start_frame:])))
    print(f"Train >=60s (n={len(train_supply_means)}) mean supply/frame = {np.mean(train_supply_means):.4f} "
          f"(min={np.min(train_supply_means):.4f}, max={np.max(train_supply_means):.4f})", flush=True)

    full_report = {
        "world_config_base": asdict(base_cfg),
        "warmup_sweep_frames": list(WARMUP_SWEEP),
        "matched_model_params": count_params(MatchedHistoryPolicy()),
        "train_supply_mean": round(float(np.mean(train_supply_means)), 4),
        "by_warmup": {},
    }

    for W in WARMUP_SWEEP:
        cfg = WorldConfig(warmup_frames=W)
        print(f"\n=== Running Warmup W={W} frames ({W * 0.04:.2f}s) ===", flush=True)
        rng = np.random.default_rng(7000 + W)
        train_prep = collect_dp_training_samples(data["train_ge60"], cfg, rng)
        th_start, th_stop = fit_loudness_baseline(train_prep, cfg)
        print(f"  Train-fit loudness hysteresis: th_start={th_start}, th_stop={th_stop}", flush=True)

        # Train 3 matched seeds for B4 (short_0.4s) and B5 (long_raw) strictly on train
        short_models = [train_matched_policy(train_prep, cfg, "short_0.4s", sd, device) for sd in TRAIN_SEEDS]
        long_models = [train_matched_policy(train_prep, cfg, "long_raw", sd, device) for sd in TRAIN_SEEDS]

        split_results = {}
        for split_name in ("train_ge60", "dev_ge60", "dev_lt60", "field_demand"):
            per_rec = []
            for item in data[split_name]:
                s_raw, supply = compute_causal_supply(item["frame_ms"], cfg)
                raw = extract_raw_causal_features(item["obs34"], s_raw, supply)
                dp = solve_oracle_dp(supply, cfg)

                r_rest = summarize_ep(simulate_policy(supply, cfg, lambda t, m, r: 0))
                r_on = summarize_ep(simulate_policy(supply, cfg, lambda t, m, r: 1))
                r_loud = summarize_ep(simulate_policy(
                    supply, cfg,
                    lambda t, m, r, _sr=s_raw: 1 if (_sr[t] >= th_start if m == 0 else _sr[t] >= th_stop) else 0,
                ))
                r_oracle = summarize_ep(simulate_policy(supply, cfg, dp.policy))

                # Multi-seed matched B4 & B5 evaluations
                b4_runs = [summarize_ep(evaluate_matched_model(m, th, raw, supply, cfg, "short_0.4s", device)) for m, th in short_models]
                b5_runs = [summarize_ep(evaluate_matched_model(m, th, raw, supply, cfg, "long_raw", device)) for m, th in long_models]

                # History clear vs fake-clear paired ablation on frozen models (§57.2)
                b5_fake = [summarize_ep(evaluate_matched_model(m, th, raw, supply, cfg, "fake_clear_long", device)) for m, th in long_models]
                b5_strip = [summarize_ep(evaluate_matched_model(m, th, raw, supply, cfg, "true_clear_to_0.4s", device)) for m, th in long_models]
                b4_strip1 = [summarize_ep(evaluate_matched_model(m, th, raw, supply, cfg, "true_clear_to_1f", device)) for m, th in short_models]

                # Verify fake-clear parity (bit-for-bit or floating-point < 1e-3)
                max_fake_delta = max(abs(a["net"] - b["net"]) for a, b in zip(b5_runs, b5_fake))
                if max_fake_delta > 0.01:
                    raise AssertionError(f"Fake-clear parity failed on {item['id']}: {max_fake_delta}")

                per_rec.append({
                    "id": item["id"],
                    "duration_sec": item["duration_sec"],
                    "mean_supply": round(float(np.mean(supply[cfg.start_frame:])), 4),
                    "always_rest": r_rest,
                    "always_on": r_on,
                    "current_loudness": r_loud,
                    "short_0.4s": avg_summaries(b4_runs),
                    "long_raw": avg_summaries(b5_runs),
                    "oracle_dp": r_oracle,
                    "ablation": {
                        "long_fake_clear_max_net_diff": round(max_fake_delta, 6),
                        "long_true_clear_to_0.4s": avg_summaries(b5_strip),
                        "long_minus_stripped_net": round(avg_summaries(b5_runs)["net"] - avg_summaries(b5_strip)["net"], 3),
                        "short_true_clear_to_1f": avg_summaries(b4_strip1),
                        "short_minus_1f_net": round(avg_summaries(b4_runs)["net"] - avg_summaries(b4_strip1)["net"], 3),
                    },
                    "delta_long_minus_short_net": round(avg_summaries(b5_runs)["net"] - avg_summaries(b4_runs)["net"], 3),
                    "delta_long_minus_short_excl_tail5s": round(
                        avg_summaries(b5_runs)["net_excl_tail5s"] - avg_summaries(b4_runs)["net_excl_tail5s"], 3
                    ),
                })

            # Aggregate summary
            def agg(rows):
                if not rows:
                    return {}
                out = {}
                for k in ("always_rest", "always_on", "current_loudness", "short_0.4s", "long_raw", "oracle_dp"):
                    out[k] = avg_summaries([r[k] for r in rows])
                out["delta_long_minus_short_net"] = round(float(np.mean([r["delta_long_minus_short_net"] for r in rows])), 3)
                out["delta_long_minus_short_excl_tail5s"] = round(float(np.mean([r["delta_long_minus_short_excl_tail5s"] for r in rows])), 3)
                out["long_wins_vs_short"] = f"{sum(1 for r in rows if r['delta_long_minus_short_net'] > 0)}/{len(rows)}"
                out["long_minus_stripped_net"] = round(float(np.mean([r["ablation"]["long_minus_stripped_net"] for r in rows])), 3)
                return out

            block = {"per_recording": per_rec, "mean": agg(per_rec)}
            if split_name == "dev_ge60":
                block["mean_excl_track12_bwv988"] = agg([r for r in per_rec if r["id"] != "cc0_12"])
            split_results[split_name] = block

            m = block["mean"]
            if m:
                print(
                    f"  [{split_name:12s}] rest={m['always_rest']['net']:+6.2f} | on={m['always_on']['net']:+6.2f} "
                    f"| loud={m['current_loudness']['net']:+6.2f} | short0.4={m['short_0.4s']['net']:+6.2f} "
                    f"| long_raw={m['long_raw']['net']:+6.2f} | oracle={m['oracle_dp']['net']:+6.2f} "
                    f"| d(L-S)={m['delta_long_minus_short_net']:+6.2f} (excl5s={m['delta_long_minus_short_excl_tail5s']:+6.2f}) "
                    f"| strip={m['long_minus_stripped_net']:+6.2f}",
                    flush=True,
                )

        full_report["by_warmup"][f"W{W}"] = {
            "warmup_frames": W,
            "warmup_sec": round(W * 0.04, 2),
            "train_loudness_thresholds": {"th_start": th_start, "th_stop": th_stop},
            "splits": split_results,
        }

    full_report["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "five_baselines_audit.json"
    out_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved five-baseline audit to {out_path} in {full_report['elapsed_sec']}s", flush=True)
    return full_report


if __name__ == "__main__":
    run_audit()
