"""M0. Energies are squared complex envelopes in arbitrary simulation units."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parent
N, BANDS, HZ, SUB, SOURCES = 32, 32, 25, 4, 6
HORIZON = 5
STEP = 1 / (HZ * SUB)
LOSS = 0.013  # fraction of energy dissipated per substep
ANGLE = 0.50
STRENGTH = 0.37
SCENES = ("NFIELD", "NPARK", "NRIVER", "PCAFETER", "PSTATION", "SPSQUARE")


def power(z):
    return z.real**2 + z.imag**2


def audio_envelopes(n):
    """Old field development recordings only. Map trailing windows to amplitude."""
    data = ROOT.parent / "real_tsl/data/demand_16k"
    rows = json.loads((data / "demand_sample_manifest.json").read_text("utf-8-sig"))["entries"]
    sys.path.insert(0, str(ROOT.parents[1] / "TSL/experiments/audio_fast_weights_v1"))
    from balanced_frontend import HOP, extract
    arrays, hashes = [], {}
    for scene in SCENES:
        row, = [r for r in rows if r["scene_code"] == scene and
                r["split"] == "field_dev_sample" and r["channel_used"] == "ch01"]
        path = data / ("demand_" + scene.lower() + "_ch01.wav")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row["wav_sha256"]:
            raise ValueError("source mismatch: " + scene)
        hashes[scene] = digest
        with wave.open(str(path)) as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
                raise ValueError("expected mono PCM16 at 16 kHz")
            x = np.frombuffer(f.readframes(n * HOP), "<i2").astype(float) / 32768
        if len(x) != n * HOP:
            raise ValueError("not enough audio")
        p = np.maximum(np.exp(extract(x)[:, :BANDS].astype(float)) - 1e-6, 0)
        # Fixed soft compression, no future peak/clip normalization.
        arrays.append(np.sqrt(p / (0.0005 + p.sum(1, keepdims=True))))
    return np.stack(arrays, axis=1), hashes


@dataclass(frozen=True)
class Drive:
    indices: np.ndarray
    force: np.ndarray
    digest: str


def make_drive(seed, frames, forced, envelopes=None):
    """Pre-generate only the external drive. Same geometry for both source families."""
    if not 0 < forced <= frames:
        raise ValueError("invalid forced duration")
    rng = np.random.default_rng(seed)
    t = np.arange(frames * SUB)[:, None] * STEP
    origin = rng.uniform(0, N, (SOURCES, 2))
    vel = rng.uniform(-1.6, 1.6, (SOURCES, 2))
    phi = rng.uniform(0, 2 * np.pi, (SOURCES, 2))
    pos = (origin + t[:, :, None] * vel + 3 * np.sin(0.69 * t[:, :, None] + phi)) % N
    # Bilinear source footprints, normalized in squared amplitude.
    corner = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    ij = (np.floor(pos).astype(int)[:, :, None, :] + corner) % N
    ix = ij[..., 0] * N + ij[..., 1]
    weights = np.prod(1 - np.abs((pos % 1)[:, :, None, :] - corner), axis=-1)
    weights /= np.linalg.norm(weights, axis=-1, keepdims=True)
    k = np.arange(BANDS)
    phase = (rng.uniform(-np.pi, np.pi, (SOURCES, BANDS)) +
             t[:, :, None] * rng.uniform(-6, 6, (SOURCES, BANDS)))
    amp = np.zeros_like(phase)
    if envelopes is None:
        center = rng.uniform(5, 26, SOURCES) + 4 * np.sin(
            t * rng.uniform(0.4, 1.2, SOURCES) + phi[:, 0])
        pulse = 0.55 + 0.45 * np.cos(t * rng.uniform(2, 10, SOURCES) + phi[:, 1])
        band = np.exp(-0.5 * ((k - center[..., None]) / 1.1)**2)
        band /= np.linalg.norm(band, axis=-1, keepdims=True)
        amp[:forced*SUB] = (band * pulse[..., None])[:forced*SUB]
    else:
        if envelopes.shape != (forced, SOURCES, BANDS):
            raise ValueError("bad drive shape")
        amp[:forced*SUB] = np.repeat(envelopes, SUB, axis=0)
    signal = amp * np.exp(1j * phase)
    force = weights[..., None] * signal[:, :, None, :]
    h = hashlib.sha256(ix.tobytes())
    h.update(force.tobytes())
    return Drive(ix, force, h.hexdigest())


class Ocean:
    """One nearest-neighbour matching per tick, alternating torus seams.

    The linear map is unitary before explicit damping. Nonlinear on-site
    mixing uses an intensity-dependent pairwise Cayley transform. No gain term.
    """
    def __init__(self, nonlinear, size=N, loss=LOSS):
        if size < 4 or size % 2 or not 0 <= loss < 1:
            raise ValueError("even size >= 4, 0 <= loss < 1")
        self.n = size
        self.z = np.zeros((size*size, BANDS), complex)
        self.nonlinear = nonlinear
        self.loss = loss
        self.tick = 0
        self.work = self.dissipated = self.energy = self.max_residual = 0.0
        ids = np.arange(size**2).reshape(size, size)
        self.neighbors = []
        for shift in (0, 1):
            for axis in (0, 1):
                perm = (np.arange(size) + 1 - 2*((np.arange(size)+shift) % 2)) % size
                self.neighbors.append(np.take(ids, perm, axis=axis).ravel())
        self.local = np.sqrt(1-loss) * np.exp(1j * np.linspace(-0.11, 0.11, BANDS))
        self.keep = np.cos(ANGLE) * self.local
        self.send = 1j * np.sin(ANGLE) * self.local

    def step(self, ix=(), force=None):
        z = self.z
        before = self.energy
        work = 0.
        if force is not None:
            # Signed work includes interference, including coincident drivers.
            pts = ix.ravel()
            unique = np.unique(pts)
            e0 = power(z[unique]).sum()
            np.add.at(z, pts, force.reshape(-1, BANDS))
            work = float(power(z[unique]).sum() - e0)
        if self.nonlinear:
            # Even/odd pairs, no wrap from highest to lowest frequency.
            offset = self.tick % 2
            a = z[:, offset:BANDS-1:2]
            b = z[:, offset+1::2]
            pair = power(a) + power(b)
            u = STRENGTH * pair / (0.10 + pair)
            c = (1-u*u)/(1+u*u)
            s = (2j*u)/(1+u*u)
            a[:], b[:] = c*a + s*b, c*b + s*a
        z = z*self.keep + z[self.neighbors[self.tick % 4]]*self.send
        self.z = z
        self.energy = float(power(z).sum())
        loss = (before+work)*self.loss
        residual = abs(self.energy - (before + work - loss))
        if not np.isfinite(self.energy) or residual > 1e-10 * max(1., self.energy):
            raise ArithmeticError("energy accounting failed")
        self.max_residual = max(self.max_residual, residual)
        self.dissipated += loss
        self.work += work
        self.tick += 1

    def advance(self, drive):
        for _ in range(SUB):
            i = self.tick
            self.step(drive.indices[i], drive.force[i])
        return power(self.z).reshape(self.n, self.n, BANDS)

