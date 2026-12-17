import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import evolution as e
import run


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = e.FrozenModels(e.DATA_ROOT, e.TSL/'checkpoints', e.torch.device('cpu'))
        cls.b = cls.bank.load6('A', 20042, 'M2')
        cls.clips = e.catalog('A')
        cls.pool = e.torch.randn(18, 125, 34, generator=e.torch.Generator().manual_seed(234))
        cls.data = {(role, domain):cls.pool[:8] for role in ('train','dev') for domain in ('Era','Old')}

    def test_disjoint(self):
        for fold in e.FOLDS:
            c = e.catalog(fold)
            sets = [{x.source for (s,d) in c if s == role for x in c[s,d]}
                    for role in ('train', 'dev', 'test')]
            self.assertEqual(len(set.union(*sets)), sum(map(len, sets)))
            self.assertEqual({x.category for x in c['test','Future']}, set(e.REGISTERED[fold][0]))
            self.assertEqual(len(c['dev','Era']), 20)
            self.assertEqual(len(c['test','Future']), 40)

    def test_dev_access(self):
        def guard(clips, role):
            self.assertIn(role, ('train','dev'))
            self.assertTrue(all(c.split == role and c.category not in e.REGISTERED['A'][0] for c in clips))
            return e.np.zeros((len(clips),125,34), dtype='float32'), None
        with patch.object(e, 'features', side_effect=guard) as access:
            e.tensors(self.b, self.clips)
            self.assertEqual(access.call_count, 4)

    def test_mutation_limits(self):
        self.assertEqual(e.Genes(2,-2).mutate((1,-1)), e.Genes(2,-2))
        for g in (-2, 0, 2):
            v = e.Genes(0,g).adapter(self.b, self.b.model).regularizer.exp()
            self.assertTrue(((v >= .4999) & (v <= 200.001)).all())

    def test_actions(self):
        args = ([.1,.2,.4,.3], [2,3,1,0], [3,1,2,0])
        self.assertEqual(e.actions('guided', *args), [False,False,True,True])
        self.assertEqual(e.actions('shuffled', *args), [True,True,False,False])
        self.assertEqual(e.actions('random_branch', *args), [False,True,False,True])
        self.assertFalse(any(e.actions('select', *args)))

    def test_budget_and_time(self):
        for slots, moves, perm, order, pick in e.schedule(42,420,60):
            self.assertEqual(len(slots), 4)
            self.assertFalse((perm == e.np.arange(4)).any())
            self.assertEqual(len(set(map(tuple,moves))),4)
            for slot in slots:
                self.assertEqual(len(slot), 9)
                for ix, start, k in slot:
                    self.assertEqual((ix < 420).sum(),4)
                    self.assertTrue(max(ix) < 480)
                    self.assertTrue(start >= 15 and start+k+10+25 <= 125)

    def test_future_prefix(self):
        m = e.Organism(self.b, 23)
        m.switch(True, 99)
        e.update(e.Genes().adapter(self.b,m), e.Genes().optimizer(m), self.pool,
                 e.draw(e.np.random.default_rng(2),0,18))
        x = self.pool.clone()
        x[:,65:] *= -3
        self.assertTrue(e.torch.equal(m.encode(x)[0][:,:65], m.encode(self.pool)[0][:,:65]))

    def test_stream_and_prune(self):
        wave = e.read_clip(self.clips['train','Era'][0])
        check = e.birth_check(self.b, 123, wave, self.pool)
        self.assertTrue(check['birth_equal'])
        self.assertGreater(check['fast_norm'], 0)
        self.assertGreater(check['deletion_max'], 0)

    def test_rebirth_clears(self):
        m = e.Organism(self.b, 23)
        opt = e.Genes().optimizer(m)
        m.switch(True, 99, opt)
        e.update(e.Genes().adapter(self.b,m), opt, self.pool, e.draw(e.np.random.default_rng(2),0,18))
        m.switch(False, 98, opt)
        self.assertFalse(any(p in opt.state for p in m.branch.parameters()))
        disabled = m.encode(self.pool)[0]
        m.switch(True, 97, opt)
        self.assertTrue(e.torch.equal(disabled, m.encode(self.pool)[0]))

    def test_trajectory(self):
        plan = e.schedule(123,8,8,2)
        curves = {a:e.run_arm(self.b,123,self.data,plan,a)[0]['curve'] for a in e.SERIAL}
        self.assertEqual(curves['full'], curves['continuous'])
        self.assertEqual(curves['slow'][0], curves['continuous'][0])
        self.assertNotEqual(curves['slow'][1]['state'], curves['continuous'][1]['state'])

    def test_shared_proposals(self):
        plan = e.schedule(88,8,8,1)
        a, b = [e.run_arm(self.b,88,self.data,plan,arm)[0]['curve'][0] for arm in ('select','lottery')]
        self.assertEqual(a['scores'], b['scores'])
        self.assertEqual(b['random_slot'], b['chosen'])
        self.assertEqual(a['dev'], min(a['scores']))

    def test_reset_pair(self):
        data = {('train','Future'):self.pool, ('test','Future'):self.pool[:4]}
        r = run.reset(self.b, 20, data, dict(genes=dict(rate=1,ridge=-1),active=False))
        self.assertEqual(r['genes'], r['structure'])
        self.assertNotEqual(r['genes'][32], r['original'][32])

    def test_seal(self):
        with tempfile.TemporaryDirectory(dir=e.HERE) as tmp:
            out = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                run.evaluate(out, self.bank)
            target = out/'foo'
            target.write_bytes(b'1')
            run.write(out/'lock.json',dict(identity=run.identity(self.bank), outputs={'foo':run.digest(target)}))
            run.check_lock(out, self.bank)
            target.write_bytes(b'2')
            with self.assertRaises(ValueError):
                run.evaluate(out, self.bank)
            self.assertFalse((out/'external').exists())


if __name__ == '__main__':
    unittest.main()
