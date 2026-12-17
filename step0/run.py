"""Two-phase experiment. Each named output directory is write-once."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from evolution import (HERE, TSL, DATA_ROOT, FOLDS, SEEDS, ARMS, GENS, STEPS, SLOTS, BATCH,
                       Genes, Organism, FrozenModels, torch, np, sys, read_clip, catalog, tensors,
                       birth_check, run_arm, schedule, episode_scores, update, draw, read_json)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    payload = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open('x', encoding='utf8') as f:
        f.write(payload + '\n')


def identity(bank):
    files = [HERE / name for name in ('PROTOCOL.md', 'evolution.py', 'run.py')]
    files += [DATA_ROOT / 'web_audio_manifest_v2.json', *bank.calibration_paths]
    files += [p for p in bank.stage6_path.glob('*/*') if p.name.endswith('M2.pt') or p.name == 'standardizer.json']
    for module in list(sys.modules.values()):
        if getattr(module, '__file__', None):
            path = Path(module.__file__).resolve()
            if path.is_relative_to(TSL) and path.suffix == '.py':
                files.append(path)
    return dict(files={str(p.relative_to(TSL.parent)): digest(p) for p in files},
                device=str(bank.device), torch=str(torch.__version__), training_id=bank.identity)


def check_lock(out, bank):
    lock = read_json(out / 'lock.json')
    if lock['identity'] != identity(bank):
        raise ValueError('Experiment or dependency changed')
    for file, sha in lock['outputs'].items():
        if digest(out / file) != sha:
            raise ValueError(f'Locked artifact changed: {file}')
    return lock


def dev(out, bank):
    signature = identity(bank)
    out.mkdir(parents=True, exist_ok=False)
    for fold in FOLDS:
        clips = catalog(fold)
        data = tensors(bank.load6(fold, SEEDS[0], 'M2'), clips)
        for seed in SEEDS:
            b = bank.load6(fold, seed, 'M2')
            plan_seed = seed + 100000 * FOLDS.index(fold)
            old, era = [len(data['train', d]) for d in ('Old', 'Era')]
            plan = schedule(plan_seed, old, era)
            wave = np.concatenate([read_clip(c) for c in clips['train', 'Era'][:4]])
            probe = birth_check(b, plan_seed, wave, data['train', 'Era'])
            seen_frames = sum((start + k + 10 + 25) * BATCH for slots, *_ in plan
                              for slot in slots for j, (_, start, k) in enumerate(slot) if j != 2)
            ledger = dict(updates=GENS*SLOTS*STEPS, train_pairs=GENS*SLOTS*STEPS*BATCH,
                          train_audio_frames=seen_frames, diagnostics=GENS*SLOTS*BATCH,
                          dev_episodes=GENS*SLOTS*sum(len(data['dev', d]) for d in ('Old', 'Era')))
            rows, states = {}, {}
            for arm in ARMS:
                rows[arm], states[arm] = run_arm(b, plan_seed, data, plan, arm)
                if arm == 'full' and rows[arm]['curve'] != rows['continuous']['curve']:
                    raise ArithmeticError('Full inheritance trajectory diverged')
            label = f'{fold}-{seed}'
            torch.save(states, out / f'{label}.pt')
            write(out / f'{label}.json', dict(parent=label, plan_seed=plan_seed, ledger=ledger,
                  regularizer=b.regularizer.cpu().tolist(), policy=b.policy, probe=probe, arms=rows))
            print(label, 'Dev', {a:round(r['curve'][-1]['dev'], 6) for a,r in rows.items()}, flush=True)
    if identity(bank) != signature:
        raise ValueError('Dependencies changed during run')
    write(out / 'lock.json', dict(identity=signature, outputs={p.name:digest(p) for p in out.iterdir()}))


def reset(base, seed, data, guided):
    specs = []
    rng = np.random.default_rng(seed)
    train = data['train', 'Future']
    for _ in range(32):
        specs.append(draw(rng, 0, len(train)))
    result = {}
    for name in ('original', 'genes', 'structure'):
        model = Organism(base, seed, fresh=True)
        model.switch(name == 'structure' and guided['active'], seed)
        dna = Genes() if name == 'original' else Genes(**guided['genes'])
        a, opt = dna.adapter(base, model), dna.optimizer(model)
        scores = {}
        for step in range(33):
            if step in (0, 8, 32):
                scores[step] = episode_scores(a, data['test', 'Future']).mean(0).tolist()
            if step < 32:
                update(a, opt, train, specs[step])
        result[name] = scores
    return result


def evaluate(out, bank):
    check_lock(out, bank)
    target = out / 'external'
    target.mkdir(exist_ok=False)
    for fold in FOLDS:
        clips = catalog(fold)
        data = tensors(bank.load6(fold, SEEDS[0], 'M2'), clips, external=True)
        for seed in SEEDS:
            label = f'{fold}-{seed}'
            dev_row = read_json(out / f'{label}.json')
            b = bank.load6(fold, seed, 'M2')
            states = torch.load(out / f'{label}.pt', map_location=bank.device, weights_only=True)
            def measure(a):
                return {d: episode_scores(a, data['test', d]).tolist() for d in ('Old', 'Era', 'Future')}
            results = {'parent':measure(b)}
            for arm in ARMS:
                info = dev_row['arms'][arm]
                m = Organism(b, seed)
                m.load_state_dict(states[arm])
                m.active = info['active']
                adapter = Genes(**info['genes']).adapter(b, m)
                results[arm] = measure(adapter)
                if arm == 'guided':
                    m.active = False
                    results['masked'] = measure(adapter)
            if results['full'] != results['continuous']:
                raise ArithmeticError('Full inheritance score mismatch')
            control = reset(b, dev_row['plan_seed']+999, data, dev_row['arms']['guided'])
            write(target / f'{label}.json', dict(parent=label, scores=results, reset=control,
                  recordings={d:[c.id for c in clips['test',d]] for d in ('Old', 'Era', 'Future')}))
            print(label, 'external done', flush=True)
    write(target / 'complete.json', dict(lock=digest(out / 'lock.json'),
          results={p.name:digest(p) for p in target.glob('*.json')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--dev-only', action='store_true')
    modes.add_argument('--reuse-dev', action='store_true')
    parser.add_argument('--run', default='v1')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', args.run):
        parser.error('Use a local run name')
    frozen = FrozenModels(DATA_ROOT, TSL / 'checkpoints', torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    (dev if args.dev_only else evaluate)(HERE / 'runs' / args.run, frozen)
