"""Read-only validation of section 35, using the Pilot 6A development panel. Run with python -B."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OMP_NUM_THREADS'] = '1'
from p4_controls import make_scene_biome
from p6_crowding import OUT, atomic_text, BANDS, sound, check_source, scores, torch, np, source, load, frozen, ThreadPoolExecutor, json, w
from p6_physics import replay, trace, net, UNIT
from p4_gru import forward
import math
torch.set_num_threads(1)

@torch.inference_mode()
def check():
    """Direct gate retention and independent B0 pool reconstruction. Columns in order 36, 56, 64, 72, 80."""
    (base, _) = frozen()
    allrows = []
    for rep in range(3):
        check_source(base, rep)
        doc = json.loads((OUT / f'crowd_{rep}.json').read_text())
        with ThreadPoolExecutor(1) as pool:
            s = sound(base, pool, doc['panel_seed'], 8)
        p = load(source(rep), 256)[0]['elite_B3_stop'].genes[:1]
        (_, m) = forward(p, s.latent)
        h = torch.zeros_like(m[0])
        h[:, 1:] = m[0, :, :-1]
        a = torch.as_tensor(p[0])
        z = torch.sigmoid(s.latent @ a[273:849].reshape(24, 24)[8:16].T + a[1049:1057] + h @ a[849:1041].reshape(24, 8)[8:16].T + a[1073:1081]).numpy()
        print('max static', rep, torch.sigmoid(a[1049:1057] + a[1073:1081]).max().item())
        med = np.median(z, axis=(0, 1))
        best = med.argmax()
        late = np.array([z[l, 160 * r + on + 6:160 * r + on + 39] for (l, y) in enumerate(s.outcomes) for (r, v) in enumerate(y) if v == 1 for on in [s.onsets[l, r]]])
        prod = late.astype(float).prod(1)
        print('gates', rep, np.round(med, 4), 'best', best, round(-0.04 / math.log(med[best]), 4), 'naive', med[best] ** 33, 'true P10/50/90', np.quantile(prod[:, best], [0.1, 0.5, 0.9]), 'max med channel', np.median(prod, axis=0).max(), 'n', len(late))
        for g in (40, 80, 240):
            rec = next((x['panel'] for x in doc['rows'] if x['g'] == g and x['z'] == 0))
            genes = load(source(rep), g)[0]['elite_B0_on'].genes
            req = (scores(genes, s.latent) > 0).cpu().numpy()
            t = trace(req, s, BANDS[0])
            k = t.hit.sum(0)
            row = []
            for energy in (36, 56, 64, 72, 80):
                pay = net(t, k - t.hit, 0.35, energy).mean() / (UNIT * 100)
                alive = (replay(t, [0.35], energy)[0, 0] < 0).sum(0)
                if energy in (36, 80):
                    assert abs(pay - rec[str(energy)]['net']) < 1e-06 and alive.sum() == rec[str(energy)]['alive_count']
                    print('endpoint', rep, g, energy, round(pay - rec[str(energy)]['net'], 7), alive.sum() - rec[str(energy)]['alive_count'])
                row.append([pay, alive.sum(), sum(alive == 0)])
            allrows.append(row)
    print('result')
    a = np.array(allrows).reshape(3, 3, 5, 3)
    for i in range(3):
        print((40, 80, 240)[i], np.round(a[:, i].mean(0)[:, 0], 5), a[:, i].sum(0)[:, 1:].T, 'min', np.round(a[:, i].min(0)[:, 0], 4))

@torch.inference_mode()
def cue_check(rep, base):
    """Four cue branches retain the original continuous history and real release jitter.
 For the mixed conditions, transplant the no-tone state 9 frames after onset.
 Only named components keep their own cue history. Scores precede cooldown.
 """
    check_source(base, rep)
    g = load(source(rep), 256)[0]['elite_B3_stop'].genes[:1]
    model = base.model
    seed = 310001000 + rep
    raw = []
    ids = []
    twins = []
    window = []
    for life in range(8):
        (gain, hist) = w.calibration(seed, life)
        parts = []
        for j in range(100):
            sc = make_scene_biome(seed, life, j, BANDS[3])
            wave = w.render(sc, sc.outcome)
            f = w.hear(wave, gain, hist)
            if sc.outcome == 1:
                ids.append((life, j * 160 + sc.onset))
                delay = sc.release - sc.onset * w.HOP
                lag = delay - (np.arange(42) + 1) * w.HOP
                window.append((lag >= 240 * 16) & (lag <= 540 * 16))
                for ear in (w.hear(w.render(sc, 0), gain, hist), f, w.hear(sc.noise, gain, hist), w.hear(w.render(sc, 2), gain, hist)):
                    twins.append(ear[sc.onset:sc.onset + 42])
            parts.append(f)
            hist = wave[-2 * w.HOP:]
        raw.append(np.concatenate(parts))
    cell = torch.nn.GRU(24, 8, batch_first=True, device=base.device).eval()
    p = torch.as_tensor(g[0], device=base.device)
    for (a, b) in zip(cell.parameters(), (p[273:849], p[849:1041], p[1041:1065], p[1065:])):
        a.copy_(b.view_as(a))

    def obs(x):
        return torch.as_tensor(base.normalizer.transform(np.stack(x)), device=base.device)
    xl = model.input_proj(obs(raw))
    eh = None
    es = []
    hs = []
    for t in range(0, 16000, 160):
        (z, eh) = model.recurrent(xl[:, t:t + 160], eh)
        es.append(z)
        hs.append(eh)
    ear = torch.cat(es, dim=1)
    true_x = model.latent(ear)
    (m, _) = cell(true_x)
    truth = forward(g, true_x)[0][0].cpu().numpy()
    (l, k) = np.array(ids).T

    def prefix(state):
        return state[l, k - 1].repeat_interleave(4, dim=0)[None].contiguous()
    x0 = []
    for (i, j) in ids:
        t = j // 160
        state = None if not t else hs[t - 1][:, i:i + 1].contiguous()
        (_, st) = model.recurrent(xl[i:i + 1, t * 160:j], state)
        x0.append(st)
    x0 = torch.cat(x0, dim=1).repeat_interleave(4, dim=1)
    h0 = prefix(m)
    X = obs(twins)
    assert torch.equal(X[::4, 9:], X[1::4, 9:]) and torch.equal(X[::4, 9:], X[2::4, 9:]) and torch.equal(X[::4, 9:], X[3::4, 9:])
    (z, ea) = model.recurrent(model.input_proj(X[:, :9]), x0)
    (_, ga) = cell(model.latent(z), h0)

    def share(t):
        return t[:, 2::4].repeat_interleave(4, dim=1)
    mask = np.stack(window)[:, 9:]

    def avg(z):
        return (z * mask).sum(1) / mask.sum(1)
    for (label, e, h) in [('intact', ea, ga), ('only_GRU', share(ea), ga), ('only_ear', ea, share(ga)), ('none', share(ea), share(ga))]:
        (z, _) = model.recurrent(model.input_proj(X[:, 9:]), e)
        x = model.latent(z)
        (o, _) = cell(x, h)
        y = x @ p[:192].view(8, 24).T + p[192:200] + o @ p[209:273].view(8, 8).T
        score = ((y.tanh() * p[200:208]).sum(-1) + p[208]).cpu().numpy()
        (u, v, no, empty) = (score[::4], score[1::4], score[2::4], score[3::4])
        if label == 'intact':
            ref = np.stack([truth[i, j + 9:j + 42] for (i, j) in ids])
            np.testing.assert_allclose(v, ref, atol=1e-05)
            print('ref maxerr', np.max(np.abs(v - ref)))
        if label == 'none':
            err = max((np.max(np.abs(q - no)) for q in (u, v, empty)))
            print('no cue state baseline residual', err)
            assert err < 1e-05
        print('minimum paired margins E-L, no tone-L, empty-L', [(avg(q) - avg(v)).min() for q in (u, no, empty)])
        print(rep, label, 'N', len(ids), 'means E/L/none/empty', np.round([avg(z).mean() for z in (u, v, no, empty)], 6), 'E>L L<none', sum(avg(u) > avg(v)), sum(avg(v) < avg(no)), 'L<empty', sum(avg(v) < avg(empty)), 'requests', *[int(((q > 0) & mask).any(1).sum()) for q in (u, v, no, empty)])
if __name__ == '__main__':
    check()
    (model_base, _) = frozen()
    for rep in range(3):
        cue_check(rep, model_base)
