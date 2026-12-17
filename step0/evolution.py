"""Step 0. All stochastic inputs are addressed by parent, generation and slot."""
import copy
from dataclasses import dataclass, replace
import hashlib
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
TSL = HERE.parents[1] / 'TSL'
sys.dont_write_bytecode = True
sys.path.insert(0, str(TSL / 'experiments/hearing_benchmark_v1'))
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from benchmark_core import (FrozenModels, FOLDS, SEEDS, encode_streams, episode_scores,
                            np, torch, read_json, rollout_5c, penalty_vector)
from models_proto_meta import ProtoResidualMetaRidge, fast_delta, INPUT_DIM, LATENT
from unseen_splits import (Clip, DATA_ROOT, REGISTERED, features, read_clip,
                           split_manifest, local_path, HORIZON, FRAMES, WARMUP)

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
SERIAL = ('continuous', 'full', 'slow')
BRANCH = ('guided', 'shuffled', 'random_branch')
ARMS = SERIAL + ('lottery', 'select') + BRANCH
GENS, SLOTS, STEPS, BATCH = 6, 4, 8, 12


def catalog(fold):
    split_manifest(DATA_ROOT)
    future, era = REGISTERED[fold]
    result = {(s, d): [] for s in ('train', 'dev', 'test') for d in ('Old', 'Era', 'Future')}
    for item in read_json(DATA_ROOT / 'web_audio_manifest_v2.json')['esc50']:
        path = local_path(DATA_ROOT, 'esc50_16k', item)
        c = Clip(path.stem, item['source_id'], item['category'], item['group'], item['split'], path)
        domain = 'Future' if c.category in future else 'Era' if c.category in era else 'Old'
        result[c.split, domain].append(c)
    return result


def tensors(base, clips, external=False):
    roles = ([('test', d) for d in ('Old', 'Era', 'Future')] + [('train', 'Future')]
             if external else [(s, d) for s in ('train', 'dev') for d in ('Old', 'Era')])
    return {k: torch.as_tensor(base.normalizer.transform(features(clips[k], k[0])[0]),
                               device=base.device, dtype=torch.float32) for k in roles}


class Organism(ProtoResidualMetaRidge):
    def __init__(self, base, seed, fresh=False):
        torch.manual_seed(seed)
        super().__init__(base.model.arm)
        if not fresh:
            self.load_state_dict(base.model.state_dict())
        self.branch = torch.nn.Sequential(torch.nn.Linear(LATENT, 8), torch.nn.Tanh(),
                                          torch.nn.Linear(8, LATENT))
        self.active = False
        self.initialize_branch(seed)
        self.to(base.device)
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def initialize_branch(self, seed):
        # Same CPU initialization for every birth, independent of other slots' random draws.
        torch.manual_seed(seed)
        self.branch[0].load_state_dict(torch.nn.Linear(LATENT, 8).state_dict())
        self.branch[2].weight.zero_()
        self.branch[2].bias.zero_()

    def switch(self, active, seed, optimizer=None):
        if active != self.active:
            self.initialize_branch(seed)
            self.active = active
            if optimizer is not None:
                for param in self.branch.parameters():
                    optimizer.state.pop(param, None)

    def encode(self, features, state=None):
        keys, state = super().encode(features, state)
        h = keys[..., INPUT_DIM:-1]
        h = h + float(self.active) * self.branch(h)
        return torch.cat((keys[..., :INPUT_DIM], h, keys[..., -1:]), -1), state


@dataclass(frozen=True)
class Genes:
    rate: int = 0
    ridge: int = 0

    def mutate(self, step):
        return Genes(*(max(-2, min(2, x + y)) for x, y in zip((self.rate, self.ridge), step)))

    def optimizer(self, model):
        return torch.optim.AdamW(model.parameters(), lr=3e-4 * 1.5**self.rate, weight_decay=0.)

    def adapter(self, base, model):
        logs = base.regularizer + self.ridge * np.log(1.5)
        return replace(base, model=model, regularizer=logs.clamp(np.log(.5), np.log(200.)))


def draw(rng, old, era):
    # Index in the concatenation [old, era], or Future alone for reset runs.
    ix = np.r_[rng.integers(old, size=4), old + rng.integers(era, size=8)] if old else rng.integers(era, size=BATCH)
    k = int(rng.integers(10, 51))
    start = int(rng.integers(WARMUP, FRAMES - 2*HORIZON - k - 25 + 1))
    return ix, start, k


def schedule(seed, old, era, generations=GENS):
    rng = np.random.default_rng(seed)
    plan = []
    for g in range(generations):
        permutation = rng.permutation(SLOTS)
        while (permutation == np.arange(SLOTS)).any():
            permutation = rng.permutation(SLOTS)
        moves = rng.permutation([[1, 0], [-1, 0], [0, 1], [0, -1]]).tolist()
        slots = [[draw(rng, old, era) for _ in range(STEPS+1)] for _ in range(SLOTS)]
        plan.append((slots, moves, permutation, rng.permutation(SLOTS), int(rng.integers(SLOTS))))
    return plan


def actions(arm, diagnostic, permutation, random_order):
    values = np.asarray(diagnostic)
    if arm == 'shuffled':
        values = values[permutation]
    order = random_order if arm == 'random_branch' else np.argsort(-values, kind='stable')
    return [arm in BRANCH and i in order[:2] for i in range(SLOTS)]


def update(adapter, opt, data, spec):
    adapter.model.train().requires_grad_(True)
    ix, start, k = spec
    q = start + k + HORIZON
    x = data[ix]
    keys = adapter.encode(x[:, :q+25])
    support = keys[:, start:start+k]
    labels = x[:, start+HORIZON:q, :32]
    prior = adapter.prior(support)
    fitted = prior + fast_delta(support, labels, prior, adapter.regularizer, 'fixed')
    query = keys[:, q:q+25]
    truth = x[:, q+HORIZON:q+25+HORIZON, :32]
    loss = .5 * ((adapter.cold(query)-truth).square().mean() + (query @ fitted-truth).square().mean())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    adapter.model.eval().requires_grad_(False)
    return loss.detach()


def metric(scores):
    return float(scores[:, :2, 1].mean())


def fingerprint(model, opt):
    h = hashlib.sha256()
    for p in model.parameters():
        for t in (p, *opt.state[p].values()):
            h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run_arm(base, seed, data, plan, arm):
    start_time = time.perf_counter()
    pool = torch.cat([data['train', d] for d in ('Old', 'Era')])
    dev = torch.cat([data['dev', d] for d in ('Old', 'Era')])
    n = len(data['dev', 'Old'])
    parent, genes = Organism(base, seed), Genes()
    opt = genes.optimizer(parent)
    curve = []
    for g, (slots, moves, perm, random_order, pick) in enumerate(plan):
        if arm == 'full':
            parent, opt = copy.deepcopy((parent, opt))
            parent.recurrent.flatten_parameters()
        if arm == 'slow':
            opt = genes.optimizer(parent)
        kids, diagnostics, losses, scores = [], [], [], []
        serial = arm in SERIAL

        def prepare(i):
            nonlocal opt
            child = parent if serial else copy.deepcopy(parent)
            if not serial:
                child.recurrent.flatten_parameters()
            dna = genes if serial else genes.mutate(moves[i])
            if not serial:
                opt = dna.optimizer(child)
            a = dna.adapter(base, child)
            losses.extend(update(a, opt, pool, s) for s in slots[i][:2])
            diag = episode_scores(a, pool[slots[i][2][0]])
            diagnostics.append(float((diag[:, 0, 1] - diag[:, 1, 1]).mean()))
            kids.append((a, dna, opt))

        def finish(i, active):
            a, dna, optimizer = kids[i]
            a.model.switch(active, seed * 100 + g * SLOTS + i, optimizer)
            losses.extend(update(a, optimizer, pool, s) for s in slots[i][3:])
            results = episode_scores(a, dev)
            scores.append(.5 * (metric(results[:n]) + metric(results[n:])))

        if serial:
            on = [False] * SLOTS
            for i in range(SLOTS):
                prepare(i)
                finish(i, False)
        else:
            for i in range(SLOTS):
                prepare(i)
            on = actions(arm, diagnostics, perm, random_order)
            for i in range(SLOTS):
                finish(i, on[i])
        trace = torch.stack(losses).cpu().tolist()
        if not np.isfinite(trace + scores + diagnostics).all():
            raise FloatingPointError((seed, arm, g))
        winner = SLOTS-1 if serial else pick if arm == 'lottery' else int(np.argmin(scores))
        chosen, genes, opt = kids[winner]
        parent = chosen.model
        curve.append(dict(generation=g+1, scores=scores, dev=scores[winner], random_slot=pick,
                          chosen=winner, genes=vars(genes), moves=moves, active=on, diagnostics=diagnostics,
                          permutation=perm.tolist(), losses=trace, state=fingerprint(parent, opt)))
    return (dict(curve=curve, elapsed_s=time.perf_counter()-start_time, active=parent.active,
                 genes=vars(genes)), parent.state_dict())


@torch.no_grad()
def stream(adapter, wave):
    keys, x = next(encode_streams(adapter, [wave]))
    prior = adapter.prior(keys[:WARMUP][None])[0].double().cpu().numpy()
    penalty = penalty_vector(adapter.regularizer.double(), 25, 'fixed').cpu().numpy()
    run, modes, events = rollout_5c(x, x.rms, prior, penalty, adapter.gate, adapter.preview)
    return x.keys, run.prediction, np.stack([w.delta for w in run.weights]), modes, run.aborts


def birth_check(base, seed, wave, pool):
    m = Organism(base, seed)
    m.switch(True, seed)
    a = Genes().adapter(base, m)
    original, born = stream(base, wave), stream(a, wave)
    for x, y in zip(original[:3], born[:3]):
        np.testing.assert_array_equal(x, y)
    assert original[3:] == born[3:]
    with torch.no_grad():
        def adapted(adapter):
            keys = adapter.encode(pool[:4])[:, 15:30].double()
            prior = adapter.prior(keys).double()
            return adapter.adapt(keys, pool[:4, 20:35, :32].double(), prior) - prior
        delta = adapted(a)
        assert torch.equal(adapted(base), delta) and delta.norm() > 0
    rng, opt = np.random.default_rng(seed), Genes().optimizer(m)
    norms = []
    for _ in range(3):
        update(a, opt, pool, draw(rng, 0, len(pool)))
        norms.append([float(m.branch[i].weight.grad.norm()) for i in (0, 2)])
    assert norms[0][0] == 0 and norms[0][1] > 0 and norms[-1][0] > 0
    before = stream(a, wave)[1]
    m.switch(False, seed, opt)
    change = float(np.nanmax(np.abs(before - stream(a, wave)[1])))
    assert change > 0
    return dict(frames=len(before), birth_equal=True, fast_norm=float(delta.norm()),
        modes=sorted(set(born[3])), fast_changes=int(np.any(
        np.diff(born[2], axis=0) != 0, axis=(1, 2)).sum()), gradients=norms, deletion_max=change,
        base_params=sum(p.numel() for p in base.model.parameters()),
        branch_params=sum(p.numel() for p in m.branch.parameters()))
