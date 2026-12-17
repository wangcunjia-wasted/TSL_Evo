"""Post-hoc Dev-only diagnostic. No retraining, no selection and no external reads."""
from run import (HERE, TSL, DATA_ROOT, FrozenModels, FOLDS, SEEDS, Genes, Organism, np, torch,
                 catalog, tensors, episode_scores, check_lock, read_json, write)
from evolution import metric

out = HERE / 'runs' / 'step0a'


def main():
    bank = FrozenModels(DATA_ROOT, TSL/'checkpoints', torch.device('cuda'))
    check_lock(out, bank)
    rows = []
    for fold in FOLDS:
        data = tensors(bank.load6(fold, SEEDS[0], 'M2'), catalog(fold))
        x = torch.cat([data['dev', d] for d in ('Old', 'Era')])
        n = len(data['dev','Old'])
        for seed in SEEDS:
            key = f'{fold}-{seed}'
            dev = read_json(out / (key+'.json'))
            b = bank.load6(fold, seed, 'M2')
            states = torch.load(out / (key+'.pt'), map_location=bank.device, weights_only=True)
            row = dict(parent=key)
            for a in ('continuous', 'select'):
                assert not dev['arms'][a]['active']
                model = Organism(b, seed)
                model.load_state_dict(states[a])
                for ridge in (0,2):
                    scores = episode_scores(Genes(ridge=ridge).adapter(b, model), x)
                    value = .5*(metric(scores[:n])+metric(scores[n:]))
                    row[f'{a}_{ridge}'] = value
                    if ridge == dev['arms'][a]['genes']['ridge']:
                        np.testing.assert_allclose(value, dev['arms'][a]['curve'][-1]['dev'], atol=1e-7)
            rows.append(row)
    averages = {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='parent'}
    write(out/'posthoc_dev.json', dict(scope='Dev only, after external evaluation', means=averages, rows=rows))
    print(averages)


if __name__ == '__main__':
    main()
