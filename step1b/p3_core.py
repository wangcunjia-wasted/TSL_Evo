"""Pilot 3: immutable genotypes, independent acoustic streams and fixed-horizon accounts."""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from probe import (DEVICE, ROUNDS, A_MIN, HERE, np, torch, encode, w, tensor)
from pilot2 import Biome, D0_HARSH, make_scene_biome
from numba import njit

ZONES = (Biome("R0", 1.04, 1.84, 200, 680, .35),
         Biome("R1", 1.04, 1.84, 240, 540, 2.),
         Biome("R2", 1.52, 2.92, 275, 525, 3.25), D0_HARSH)
WIDTH = (209, 602, 609)
N = 8
ROOT = 713000
CAL, TRAIN, EXAM, TRANSFER, GUARD = range(5)


def seed(rep, use, zone, gen):
    # Injective development namespace. Do not allow arbitrary audio seeds.
    if not (0 <= rep < 1000 and 0 <= use <= GUARD and 0 <= zone < 4 and 0 <= gen <= 40):
        raise ValueError("bad development stream")
    return ROOT + 10000*rep + 1000*use + 100*zone + gen


def rng(rep, zone, gen, channel):
    return np.random.default_rng([ROOT, rep, zone, gen, channel])


@dataclass
class Sound:
    latent: torch.Tensor
    outcomes: np.ndarray
    releases: np.ndarray
    onsets: np.ndarray
    biome: Biome


def render_life(key, life, biome, exam=0, rounds=ROUNDS):
    gain, hist = w.calibration(key, life)
    x, labels = [], []
    for j in range(rounds):
        s = make_scene_biome(key, life, j, biome)
        audio = w.render(s, s.identities[exam])
        x.append(w.hear(audio, gain, hist))
        hist = audio[-2*w.HOP:]
        labels.append((s.outcome, s.release or -1, s.onset))
    return np.concatenate(x), np.array(labels, dtype=np.int64)


def submit(pool, key, count, biome, exam=0, rounds=ROUNDS):
    return [pool.submit(render_life, key, l, biome, exam, rounds) for l in range(count)]


def listen(base, jobs, biome):
    waves, meta = zip(*(f.result() for f in jobs))
    y, t, on = np.array(meta).transpose(2, 0, 1)
    return Sound(encode(base, waves), y.copy(), t.copy(), on.copy(), biome)


def multileak(v, alpha):
    """Causal per-channel IIR. Fold channels into batch, never mix lives."""
    n, l, t, d = v.shape
    b = 128
    blocks = (t+b-1)//b
    # (individual x channel, life, block, time within block)
    x = torch.nn.functional.pad(v.permute(0, 3, 1, 2), (0, blocks*b-t))
    x = x.reshape(n*d, l*blocks, b)
    a = alpha.reshape(n*d, 1, 1)
    q = 1-a
    k = torch.arange(b, device=v.device)
    lag = k[None, :] - k[:, None]
    kernel = (a*q.pow(lag.clamp_min(0))).masked_fill(lag < 0, 0)
    local = torch.bmm(x, kernel).reshape(n*d, l, blocks, b)
    j = torch.arange(blocks, device=v.device)
    lag = j[None, :] - j[:, None] - 1
    carry = q.pow(lag.clamp_min(0)*b).masked_fill(lag < 0, 0)
    initial = torch.bmm(local[..., -1].contiguous(), carry)
    states = local + initial[..., None] * q.pow(k+1).unsqueeze(1)
    return states.reshape(n, d, l, -1)[..., :t].permute(0, 2, 3, 1)


@torch.inference_mode()
def forward(g, h):
    p = tensor(g)
    n, l, t = len(p), h.size(0), h.size(1)
    x = h.reshape(1, l*t, 24).expand(n, -1, -1)
    memory = None
    if p.size(1) in WIDTH[1:]:
        signals = torch.tanh(x @ p[:, 209:401].reshape(n, 8, 24).mT + p[:, None, 401:409])
        a = p[:, 601:].sigmoid().expand(-1, 8).contiguous()
        memory = multileak(signals.reshape(n, l, t, 8), a)
        x = x + memory.reshape(n, l*t, 8) @ p[:, 409:601].reshape(n, 24, 8).mT
    elif p.size(1) != 209:
        raise ValueError("genotype")
    hidden = torch.tanh(x @ p[:, :192].reshape(n, 8, 24).mT + p[:, None, 192:200])
    scores = (hidden*p[:, None, 200:208]).sum(-1) + p[:, 208, None]
    return scores.reshape(n, l, t), memory


def initial(rep, zone, h):
    gen = rng(rep, zone, 0, 1)
    g = np.zeros((N, 609), np.float32)
    for i, j, d in ((0, 200, 24), (200, 208, 8), (209, 409, 24)):
        g[:, i:j] = gen.uniform(-d**-.5, d**-.5, (N, j-i))
    a = np.exp(rng(rep, zone, 0, 2).uniform(np.log(.005), np.log(.5), (N, 8)))
    g[:, 601:] = np.log(a/(1-a))
    s = forward(g[:, :209], h)[0].cpu().numpy()
    g[:, 208] = -np.quantile(s, .995, axis=(1, 2))
    if not np.all(np.abs(g[:, 208]) <= 5):
        raise ValueError("calibration")
    return [g[:, :d].copy() for d in WIDTH]


def mutations(rep, zone, gen, count, incoming=False):
    k = 10 if incoming else 4
    step = np.full(609, .035)
    step[208], step[409:601], step[601:] = .04, .08, .35
    scales = [.3] if incoming else [.3, 1., 2.5]
    shape = (count, len(scales))
    delta = np.concatenate([rng(rep, zone, gen, k+i).standard_normal((*shape, d))
                            for i, d in enumerate((601, 8))], axis=-1)
    return (delta*step*np.array(scales)[None, :, None]).astype('float32')


def perturb(g, delta):
    z = g + delta[:, :g.shape[1]]
    np.clip(z[:, :601], -5, 5, out=z[:, :601])
    np.clip(z[:, 601:], A_MIN, 0, out=z[:, 601:])
    return z


@njit
def accounts(fire, y, releases, warm, end, cost, frames, hop, ready):
    """Integer 1/10000 energy units. Live and ghost paths coincide until death."""
    batch, lives, _ = fire.shape
    out = np.zeros((batch, lives, 9), np.int64)
    for n in range(batch):
        for l in range(lives):
            row = out[n, l]
            cash, last, death = 200000, -ready, -1
            for j in range(y.shape[1]):
                start = j*frames
                cash -= 10000
                if cash <= 0 and death < 0:
                    death = start*hop
                r = releases[l, j]
                arrival = start*hop + r
                before = row[3]
                for i in range(start, start+frames):
                    t = (i+1)*hop
                    if r > 0 and arrival <= t:
                        if warm <= arrival-last <= end:
                            cash += 100000
                            row[4+y[l, j]] += 1
                            if death < 0:
                                row[8] += 1
                        r = -1
                    if fire[n, l, i]:
                        row[2] += 1
                        if t-last >= ready:
                            last = t
                            row[3] += 1
                            cash -= cost
                            if death < 0:
                                row[7] += 1
                                if cash <= 0:
                                    death = t
                if y[l, j] == 2 and row[3] > before:
                    row[6] += 1
            row[0], row[1] = cash-200000, death
    return out


def evaluate(g, s, traces=False):
    b = s.biome
    fires = np.concatenate([(forward(g[i:i+8], s.latent)[0] > 0).cpu().numpy()
                            for i in range(0, len(g), 8)])
    rows = accounts(fires, s.outcomes, s.releases, b.warm_ms*w.MS, b.end_ms*w.MS,
                    round(b.cost*10000), w.FRAMES, w.HOP, w.READY)
    return (rows, fires) if traces else rows


def metrics(rows, y):
    net = rows[:, 0]/(10000*y.shape[1])
    alive = rows[:, 1] < 0
    totals = rows.sum(0)
    rates = [float(totals[4+i]/max(1, (y == i).sum())) for i in range(3)]
    return dict(net=float(net.mean()), lives=len(rows), survival=int(alive.sum()),
                positive=int((net > 0).sum()), viable=int((alive & (net > 0)).sum()),
                early=rates[0], late=rates[1], false_open=rates[2],
                requests=float(rows[:, 2].mean()), opens=float(rows[:, 3].mean()),
                rejected=int(totals[2]-totals[3]), live_opens=int(totals[7]),
                live_hits=int(totals[8]), hit_rate=float((totals[4]+totals[5])/max(1, totals[3])))

