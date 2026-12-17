"""Pilot 7B-2 world definitions, strictly paired 5-zone audio rendering, and uniform-pitch probes.

All parameters come from explicit Biome configs — ZERO hard-coded B3 constants anywhere.
Dev namespace root: 510,000,000 (disjoint from all prior pilots and sealed graduation 610199).
"""
from dataclasses import dataclass
import numpy as np
from pilot2 import Biome
from pilot4 import w, Sound, encode
from p7b_world import weather, labels, PRIOR

SEED_ROOT = 510000000

ARMS = ("Flat-36", "Flat-80", "Bridge-80")
COSTS = (0.20, 0.45, 0.85, 1.35, 2.00)
WINDOWS = ((200, 680), (210, 630), (220, 590), (230, 560), (240, 540))
FLAT_LATE = (1.84, 1.84, 1.84, 1.84, 1.84)
BRIDGE_LATE = (1.04, 1.24, 1.44, 1.64, 1.84)

RES = {
    "Flat-36": (64, 36, 36, 36, 36),
    "Flat-80": (64, 80, 80, 80, 80),
    "Bridge-80": (64, 80, 80, 80, 80),
}

BIOMES = {
    "Flat-36": tuple(
        Biome(f"Flat36_W{z}", 1.04, ld, w0, w1, c)
        for z, (ld, (w0, w1), c) in enumerate(zip(FLAT_LATE, WINDOWS, COSTS))
    ),
    "Flat-80": tuple(
        Biome(f"Flat80_W{z}", 1.04, ld, w0, w1, c)
        for z, (ld, (w0, w1), c) in enumerate(zip(FLAT_LATE, WINDOWS, COSTS))
    ),
    "Bridge-80": tuple(
        Biome(f"Bridge80_W{z}", 1.04, ld, w0, w1, c)
        for z, (ld, (w0, w1), c) in enumerate(zip(BRIDGE_LATE, WINDOWS, COSTS))
    ),
}

# Exact integer check for 1/840 accounting (p6_physics.UNIT == 840)
for _c in COSTS:
    assert abs(round(_c * 840) / 840 - _c) < 1e-12, f"Cost {_c} not exact multiple of 1/840"


def seed(rep: int, kind: int, z: int, g: int, extra: int = 0) -> int:
    if not (0 <= rep < 5 and 0 <= kind < 40 and 0 <= z < 5 and 0 <= g <= 300 and 0 <= extra < 20):
        raise ValueError(f"out of 7B-2 dev namespace: {(rep, kind, z, g, extra)}")
    return SEED_ROOT + rep * 10000000 + kind * 200000 + z * 10000 + g * 20 + extra


def render_biome_life(
    key: int,
    life: int,
    biome: Biome,
    prior_key: str,
    *,
    exam_mode: str = "clued",
    rounds: int = 100,
    jitter: bool = False,
):
    """Render one continuous life with exact biome timing & optional uniform-pitch / gap jitter.

    exam_mode:
      - 'clued'      : normal cue matching outcome
      - 'swap'       : Early/Late swapped on food trials (preserving local conditional ratio)
      - 'indep'      : independent cue draw matching local prior
      - 'pitch_900'  : ALL cues (including Empty!) replaced by 900 Hz, preserving shift/phase/onset/bg/release
      - 'pitch_2200' : ALL cues (including Empty!) replaced by 2200 Hz, preserving shift/phase/onset/bg/release
      - 'no_cue'     : zero cue tone (background + release chime only)
    """
    gain, hist = w.calibration(key, life)
    lens = np.full(rounds, 160, dtype=np.int64)
    if jitter:
        assert rounds % 2 == 0
        lens += w.rng(key, life, 77).permutation(np.array([-20, 20] * (rounds // 2)))
    total_frames = int(lens.sum())
    raw = np.empty((total_frames, 34), np.float32)
    events = np.empty((rounds, 4), np.int64)  # (n_frames, outcome, release_sample_or_-1, onset)
    offset = 0

    for j, n in enumerate(lens):
        n = int(n)
        onset, shifts, bg, shift, phase = weather(key, life, j)
        ids = labels(key, life, j, prior_key)
        y = ids[0]
        if y == 2:
            rel = None
        else:
            d = biome.early_s if y == 0 else biome.late_s
            rel = onset * w.HOP + int(round(w.SR * d)) + int(shifts[y])

        if n > 160:
            rnd = w.rng(key, life, 5, j)
            w.background(rnd, 160 * w.HOP)
            mult = rnd.uniform(0.80, 1.18)
            bg_ext = w.background(w.rng(key, life, 5, j), n * w.HOP)
            wave = np.concatenate((bg, mult * bg_ext[160 * w.HOP:]))
        else:
            wave = bg[:n * w.HOP].copy()

        if exam_mode == "clued":
            freq = (400, 900, 2200)[ids[0]]
        elif exam_mode == "swap":
            freq = (400, 900, 2200)[ids[1]]
        elif exam_mode == "indep":
            freq = (400, 900, 2200)[ids[2]]
        elif exam_mode == "pitch_900":
            freq = 900
        elif exam_mode == "pitch_2200":
            freq = 2200
        elif exam_mode == "no_cue":
            freq = None
        else:
            raise ValueError(f"Unknown exam_mode: {exam_mode}")

        if freq is not None:
            wave[onset * w.HOP:(onset + 6) * w.HOP] += w.tone(freq * (1 + shift), phase, 6 * w.HOP, 0.115)
        if rel is not None:
            assert rel + 3 * w.HOP <= n * w.HOP, f"release {rel} exceeds round len {n*w.HOP}"
            wave[rel:rel + 3 * w.HOP] += w.tone(4800 * (1 + shift), phase, 3 * w.HOP, 0.12)

        raw[offset:offset + n] = w.hear(wave, gain, hist)
        hist = wave[-2 * w.HOP:].copy()
        events[j] = (n, y, rel if rel is not None else -1, onset)
        offset += n

    return raw, events


def render_paired_zone_life(key: int, life: int, z: int, rounds: int = 100):
    """Render strictly paired Flat vs Bridge training life for zone z (West 6/24/70%).

    Guarantees:
      - Identical weather, background, outcomes, onset, cue tones across Flat and Bridge;
      - On z == 4 (W4), Bridge late_s == Flat late_s == 1.84s -> bit-exact identical audio!
      - On z < 4, ONLY the 4800 Hz release chime on Late trials moves to Bridge's late_s[z].
    """
    b_flat = BIOMES["Flat-80"][z]
    b_bridge = BIOMES["Bridge-80"][z]
    same_delay = (b_flat.late_s == b_bridge.late_s) and (b_flat.early_s == b_bridge.early_s)

    raw_f, ev_f = render_biome_life(key, life, b_flat, "West", exam_mode="clued", rounds=rounds)
    if same_delay:
        raw_b, ev_b = raw_f.copy(), ev_f.copy()
    else:
        raw_b, ev_b = render_biome_life(key, life, b_bridge, "West", exam_mode="clued", rounds=rounds)
        # Verify identical outcomes & onsets; identical release on Early/Empty trials
        assert np.array_equal(ev_f[:, 1], ev_b[:, 1])
        assert np.array_equal(ev_f[:, 3], ev_b[:, 3])
        non_late = ev_f[:, 1] != 1
        assert np.array_equal(ev_f[non_late, 2], ev_b[non_late, 2])
    return raw_f, ev_f, raw_b, ev_b


def build_paired_zone_sounds(base, pool, rep: int, g: int, n_lives: int = 4, rounds: int = 100, kind: int = 1):
    """Build paired Sound objects for all 5 zones x {Flat, Bridge} in one generation."""
    jobs = [
        pool.submit(render_paired_zone_life, seed(rep, kind, z, g), l, z, rounds)
        for z in range(5)
        for l in range(n_lives)
    ]
    out = []
    for z in range(5):
        chunk = [j.result() for j in jobs[z * n_lives:(z + 1) * n_lives]]
        rf, ef, rb, eb = zip(*chunk)
        ef = np.stack(ef)  # (L, R, 4)
        eb = np.stack(eb)
        b_f36 = BIOMES["Flat-36"][z]
        b_f80 = BIOMES["Flat-80"][z]
        b_br = BIOMES["Bridge-80"][z]
        if z == 4:
            # Hard assertion: W4 audio is bit-exact identical across all 3 arms
            assert np.array_equal(np.stack(rf), np.stack(rb))
            assert np.array_equal(ef, eb)
            h_f = encode(base, np.stack(rf))
            s_f36 = Sound(h_f, ef[:, :, 1].copy(), ef[:, :, 2].copy(), ef[:, :, 3].copy(), b_f36)
            s_f80 = Sound(h_f, ef[:, :, 1].copy(), ef[:, :, 2].copy(), ef[:, :, 3].copy(), b_f80)
            s_br = Sound(h_f, eb[:, :, 1].copy(), eb[:, :, 2].copy(), eb[:, :, 3].copy(), b_br)
        else:
            stacked = np.concatenate([np.stack(rf), np.stack(rb)], axis=0)
            h_both = encode(base, stacked)
            h_f = h_both[:n_lives].contiguous()
            h_b = h_both[n_lives:].contiguous()
            s_f36 = Sound(h_f, ef[:, :, 1].copy(), ef[:, :, 2].copy(), ef[:, :, 3].copy(), b_f36)
            s_f80 = Sound(h_f, ef[:, :, 1].copy(), ef[:, :, 2].copy(), ef[:, :, 3].copy(), b_f80)
            s_br = Sound(h_b, eb[:, :, 1].copy(), eb[:, :, 2].copy(), eb[:, :, 3].copy(), b_br)
        out.append((z, {"Flat-36": s_f36, "Flat-80": s_f80, "Bridge-80": s_br}))
    return out
