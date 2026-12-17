"""Pilot 3 evolution. Always use the same checkpoint directory for a resume."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from probe import frozen, A_MIN
from p3_core import (np, torch, HERE, DEVICE, N, ZONES, CAL, TRAIN, ROUNDS, WIDTH,
                     w, seed, rng, initial, mutations, perturb, evaluate, metrics, submit, listen)


@dataclass
class Population:
    genes: np.ndarray
    lineage: list


def branches(g, fork):
    return ('off', 'on') if g <= fork else ('off', 'on', 'stop')


def newcomers(g, z, path):
    return g > 0 and g % 4 == 0 and z > 0 and path == 'on'


def pool_for(rep, z, g, path, parents, source):
    # A candidate's ID identifies its birth; reevaluated parents keep the same ID.
    def born(slot, parent=None, immigrant=False):
        ident = f'{path}/r{z}/g{g}/s{slot}'
        return dict(id=ident, parent=parent['id'] if parent else None,
                    arrival=ident if immigrant else (parent['arrival'] if parent else None),
                    local_birth=g if parent and not immigrant else -1)
    if g == 0:
        return parents.genes, [born(i) for i in range(N)], []
    p = parents.genes
    delta = mutations(rep, z, g, N)
    delta = np.stack((delta, -delta), axis=2).reshape(N*6, -1)
    pop = np.vstack((p, perturb(np.repeat(p, 6, axis=0), delta)))
    meta = parents.lineage + [born(N+i, parents.lineage[i//6]) for i in range(N*6)]
    slots = []
    if newcomers(g, z, path):
        chosen = rng(rep, z, g, 6).permutation(N)[:2]
        variants = perturb(source.genes[:2], mutations(rep, z, g, 2, True)[:, 0])
        for i, rank in enumerate(chosen):
            j = N+int(rank)*6
            for slot, gene in ((j, source.genes[i]), (j+1, variants[i])):
                pop[slot] = gene
                meta[slot] = born(slot, source.lineage[i], True)
                slots.append(slot)
    return pop, meta, slots


def advance(rep, z, g, path, parents, source, sound):
    start = time.perf_counter()
    pop, meta, slots = pool_for(rep, z, g, path, parents, source)
    rows = evaluate(pop, sound)
    scores = rows[:, :, 0].sum(1)
    key = rng(rep, z, g, 7).permutation(len(scores))
    top = np.lexsort((key, -scores))[:N]
    cutoff = scores[top[-1]]
    migrated = [i for i in slots if i in top]
    selected = [meta[i] for i in top]
    local = [i for i in top if i >= N and i not in slots and meta[i]['arrival']]
    frames = len(pop)*sound.latent.shape[0]*sound.latent.shape[1]
    a = pop[N:, 601:]
    record = dict(gen=g, zone=z, path=path, frames=frames, branch_frames=frames if a.size else 0,
                  seed=seed(rep, TRAIN, z, g), line=selected, top=top.tolist(),
                  cutoff=int(cutoff), immigrant_slots=slots,
                  entrants=[meta[i] for i in slots], selected_immigrants=len(migrated),
                  strict=sum(int(scores[i] > cutoff) for i in migrated),
                  tied=sum(int(scores[i] == cutoff) for i in migrated),
                  local_born_selected=len(local),
                  immigrant_descendants=sum(bool(m['arrival']) for m in selected),
                  immigration_survival=[int((rows[i, :, 1] < 0).sum()) for i in slots],
                  top_survival=(rows[top, :, 1] < 0).sum(1).tolist(),
                  train=metrics(rows[top[0]], sound.outcomes),
                  bound_count=int(((a <= np.float32(A_MIN)) | (a >= 0)).sum()),
                  alpha_count=int(a.size), seconds=time.perf_counter()-start)
    return Population(pop[top].copy(), selected), record, rows


def atomic_text(p, obj):
    tmp = p.with_suffix('.part')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
    tmp.replace(p)


def save(path, g, state, records, ledgers, elapsed, audio_time):
    target = path/f'g{g:02d}.npz'
    if target.exists():
        raise FileExistsError(target)
    data = {k: v.genes for k, v in state.items()}
    data.update({'counts_'+k: v for k, v in ledgers.items()})
    data['log'] = json.dumps(dict(records=records, seconds=elapsed, audio_seconds=audio_time),
                             allow_nan=False)
    tmp = target.with_suffix('.writing')
    with tmp.open('wb') as out:
        np.savez_compressed(out, **data)
    tmp.replace(target)


def load(path, g, logs_only=False):
    with np.load(path/f'g{g:02d}.npz', allow_pickle=False) as f:
        log = json.loads(f['log'].item())
        if logs_only:
            return log
        return {k: Population(f[k], v['line']) for k, v in log['records'].items()}, log


def tag(a, z, path):
    return f'P{a}_R{z}_{path}'


def fingerprint(base):
    h = hashlib.sha256()
    for x in list(base.model.state_dict().values()) + [base.normalizer.mean, base.normalizer.std]:
        h.update(np.asarray(x.detach().cpu() if torch.is_tensor(x) else x).tobytes())
    return h.hexdigest()


def train(path, rep=0, smoke=False, resume=False):
    base, _ = frozen()
    fork, finish, rounds, lives = (4, 8, 3, 2) if smoke else (32, 40, ROUNDS, 4)
    files = [HERE/x for x in ('pilot3.py','p3_core.py','pilot2.py','probe.py')] + [Path(w.__file__)]
    config = dict(rep=rep, smoke=smoke, fork=fork, finish=finish, rounds=rounds, lives=lives,
                  zones=[vars(b) for b in ZONES], frozen_sha256=fingerprint(base),
                  torch=str(torch.__version__), device=str(DEVICE),
                  files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    state, first = {}, 0
    if resume:
        if json.loads((path/'config.json').read_text()) != config:
            raise ValueError('incompatible run or code changed')
        while (path/f'g{first:02d}.npz').exists():
            first += 1
        if first:
            state, _ = load(path, first-1)
    else:
        path.mkdir(exist_ok=False, parents=True)
        atomic_text(path/'config.json', config)
    with ThreadPoolExecutor(4) as pool:
        for g in range(first, finish+1):
            start = time.perf_counter()
            nxt, records, ledgers = {}, {}, {}
            audio_time = 0.
            def jobs(z):
                return submit(pool, seed(rep, TRAIN, z, g), lives, ZONES[z], 0, rounds)
            batch = jobs(0)
            for z, b in enumerate(ZONES):
                tick = time.perf_counter()
                if g == 0:
                    cal = listen(base, submit(pool, seed(rep, CAL, z, 0), 2, b, 0, rounds), b)
                    heads = initial(rep, z, cal.latent)
                s = listen(base, batch, b)
                if DEVICE.type == 'cuda':
                    torch.cuda.synchronize()
                audio_time += time.perf_counter()-tick
                if z < 3:
                    batch = jobs(z+1)
                for arm, width in enumerate(WIDTH):
                    for branch in branches(g, fork):
                        src = 'on' if g == fork+1 and branch == 'stop' else branch
                        parents = state[tag(arm,z,src)] if g else Population(heads[arm], [])
                        source = state[tag(arm,z-1,src)] if newcomers(g,z,branch) else None
                        k = tag(arm,z,branch)
                        nxt[k], records[k], ledgers[k] = advance(rep, z, g, branch, parents, source, s)
                        if z == 0 or g < 4:
                            ref = tag(arm,z,'off')
                            if not np.array_equal(nxt[ref].genes,nxt[k].genes) or not np.array_equal(ledgers[ref],ledgers[k]):
                                raise AssertionError('unpaired controls')
            elapsed = time.perf_counter()-start
            save(path, g, nxt, records, ledgers, elapsed, audio_time)
            state = nxt
            print(f'g{g:02d} {elapsed:.1f}s  P2 ON training net:',
                  [round(records[tag(2,z,"on")]['train']['net'],3) for z in range(4)], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--rep', type=int, default=0)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    if not re.fullmatch('pilot3[a-zA-Z0-9_]*', args.name) or not 0 <= args.rep < 900:
        ap.error('use pilot3... name and rep 0..899')
    train(HERE/'runs'/args.name, args.rep+(900 if args.smoke else 0), args.smoke, args.resume)


if __name__ == '__main__':
    main()

