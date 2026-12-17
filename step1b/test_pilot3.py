import unittest
from p3_core import *
from pilot3 import Population, pool_for, advance, tag
from pilot2 import replay_biome
from probe import forward as old_forward, frozen
from selection import replay


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.h = tensor(np.random.default_rng(15).normal(size=(2, 329, 24)))
        self.g = initial(989, 0, self.h)

    def test_birth_and_tied(self):
        x, y, z = self.g
        np.testing.assert_array_equal(y, z[:, :602])
        for p in (y,z):
            self.assertTrue(torch.equal(forward(x,self.h)[0],forward(p,self.h)[0]))
        z[:,409:601] = .04
        z[:,601:] = z[:,601,None].copy()
        p, q = forward(z[:,:602],self.h), forward(z,self.h)
        for a,b in zip(p,q):
            self.assertTrue(torch.equal(a,b))
        self.assertTrue(torch.equal(p[0]>0,q[0]>0))
        torch.testing.assert_close(p[0], old_forward(z[:,:602],self.h)[0],atol=1e-5,rtol=1e-5)

    def test_recurrence(self):
        a = tensor([[.005, .02, .4, .5]])
        v = self.h[None,:,:,:4]
        expected = torch.zeros_like(v)
        for j in range(v.shape[2]):
            expected[:,:,j] = a*v[:,:,j]+(1-a)*expected[:,:,j-1]
        torch.testing.assert_close(multileak(v,a),expected,atol=2e-6,rtol=2e-5)

    def test_synchronous_copy(self):
        old = []
        for zone in range(3):
            p = Population(self.g[2]+zone*.01, [])
            g, line, _ = pool_for(989,zone,0,'on',p,None)
            old.append(Population(g,line))
        g1, _, s1 = pool_for(989,1,4,'on',old[1],old[0])
        g2, m, s2 = pool_for(989,2,4,'on',old[2],old[1])
        ref,_,_ = pool_for(989,2,4,'off',old[2],None)
        np.testing.assert_array_equal(g1[s1[0]],old[0].genes[0])
        np.testing.assert_array_equal(g2[s2[0]],old[1].genes[0])
        self.assertEqual(np.flatnonzero((g2!=ref).any(1)).tolist(),sorted(s2))
        self.assertEqual(len(g2),56)
        self.assertTrue(all(m[i]['arrival'] and m[i]['local_birth']==-1 for i in s2))
        # No account state carried in Population. Compare source/local frame by frame.
        for a,b in zip(forward(g2[s2[::2]],self.h),forward(old[1].genes[:2],self.h)):
            self.assertTrue(torch.equal(a,b))
        mutated = perturb(old[1].genes, np.full((8,609),-10.,dtype=np.float32))
        self.assertTrue(np.all(mutated[:,601:] == np.float32(A_MIN)))

    def test_accounts(self):
        r = np.random.default_rng(71)
        y = r.integers(3,size=(4,100))
        t = np.where(y==2,-1,r.integers(32000,94000,size=y.shape))
        f = r.random((4,4,16000)) < np.array([.0,.001,.05,.7])[:,None,None]
        for b in ZONES:
            res=accounts(f,y,t,b.warm_ms*16,b.end_ms*16,round(b.cost*10000),160,640,9600)
            for i,l in np.ndindex(4,4):
                row=res[i,l]
                ref=replay_biome(f[i,l],y[l],t[l],b)
                self.assertAlmostEqual(row[0]/1e6,ref['net'])
                self.assertEqual(row[2:7].tolist(),[ref[k] for k in (
                    'requested','opens','early_hits','late_hits','empty_opens')])
                if b == D0_HARSH:
                    check=replay(f[i,l],y[l],t[l])
                    self.assertEqual(row[1],check['death'] if not check['alive'] else -1)
        self.assertEqual(res[0,0,1],19*160*640)
        self.assertEqual(res[3,0,7],5)

    def test_fresh(self):
        f=np.zeros((2,1,160),bool)
        f[:,:,0]=True
        f[:,:,15]=True
        z=accounts(f,np.array([[0]]),np.array([[640+4800]]),4800,8000,45000,160,640,9600)
        self.assertEqual(z[0,0].tolist(),[0,-1,2,2,1,0,0,2,1])
        np.testing.assert_array_equal(z[0],z[1])

    def test_world_identity(self):
        for j in range(8):
            s=make_scene_biome(712889,0,j,ZONES[3])
            ref=w.scene(712889,0,j)
            self.assertEqual(s.release,ref.release)
            for i in range(3):
                np.testing.assert_array_equal(w.render(s,s.identities[i]),w.render(ref,ref.identities[i]))

    def test_pairing_keys(self):
        keys=[seed(rep,u,z,g) for rep in range(2) for u in range(5)
              for z in range(4) for g in range(41)]
        self.assertEqual(len(keys),len(set(keys)))
        self.assertGreater(min(keys),710000)
        for i in range(3):
            z=perturb(self.g[i],mutations(989,0,1,8)[:,0])
            np.testing.assert_array_equal(z[:,:209],perturb(self.g[0],mutations(989,0,1,8)[:,0]))

if __name__ == '__main__':
    unittest.main()

