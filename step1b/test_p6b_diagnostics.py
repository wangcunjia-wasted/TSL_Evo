import unittest
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from p6b_evolve import BANDS, frozen, submit, seed, start, make_pool, schedule
from pilot4 import evaluate, Population
from p3_core import listen
from p6b_probe import accepted, diagnose, panel
from p6b_exams import exchange, pond, pick_local, targets
from p6_physics import Trace


class Diagnostics(unittest.TestCase):
    def test_prefix(self):
        base,_=frozen()
        stream=seed(0,8,3,8)
        with ThreadPoolExecutor(1) as pool:
            sample=panel(base,pool,stream,2,8)
            other=listen(base,submit(pool,stream,2,BANDS[3],0,8),BANDS[3])
        np.testing.assert_array_equal(sample.sound.outcomes,other.outcomes)
        np.testing.assert_allclose(sample.sound.latent.cpu(),other.latent.cpu(),atol=1e-5)
        _,multi,_=start(0,3,sample.sound.latent)
        candidates,_=make_pool(Population(multi,[]),schedule(0,3,1))
        genes=candidates[10::6].copy()
        self.assertTrue(genes[:,209:273].any())
        probe,request,actual=diagnose(genes,sample)
        rows,ref=evaluate(genes,other,True)
        np.testing.assert_array_equal(request,ref)
        for i,p in enumerate(probe):
            self.assertEqual(p['early']['hits'][0],int(rows[i,:,4].sum()))
            self.assertEqual(p['late']['hits'][0],int(rows[i,:,5].sum()))
            self.assertTrue(0<min(p['z'])<=max(p['z'])<1)

    def test_cooldown(self):
        req=np.zeros((1,1,3,60),bool)
        mask=np.zeros((1,60),bool)
        mask[:,19:27]=True
        req[0,0,:,19]=True
        req[0,0,1,5]=True
        req[0,0,2,4]=True
        used=accepted(req,np.array([[15]]),mask)
        self.assertEqual(used.tolist(),[[[True,False,True]]])
        mask[:]=False
        mask[:,0]=True
        req[:,:,:,0]=True
        self.assertFalse(accepted(req,np.array([[13]]),mask).any())
        self.assertTrue(accepted(req,np.array([[14]]),mask).all())

    def test_local(self):
        pop=Population(None,[dict(arrival=None,local_birth=245),dict(arrival='x',local_birth=240),
                             dict(arrival='j',local_birth=243),dict(arrival='z',local_birth=247)])
        self.assertEqual(pick_local(pop,[0,1,3,2],240),3)
        self.assertIsNone(pick_local(pop,[1,0],240))

    def test_interventions(self):
        def sample(late):
            return dict(groups=dict(A3_stop=dict(local=1,seats=[
                dict(line=i,qualified=True,paired=dict(late_capable=i in late)) for i in range(8)])))
        self.assertEqual(targets(sample([0,3]),sample([3,4])),
                         [('A3_stop',1,True,False),('A3_stop',3,False,True)])

    def test_pond(self):
        y=np.tile(np.arange(100)%4,(8,1))
        h=np.stack([y==0,y==1]*4).astype(np.int8)
        t=Trace(np.empty(8),h,h,np.zeros_like(h))
        self.assertEqual(pond(t,y,80)['alive'],64)
        a=exchange(['early','late']*4,t,y,36)
        self.assertGreater(a['1']['late'],a['1']['early'])
        self.assertLess(a['7']['late'],a['7']['early'])
        self.assertEqual(a['4']['late'],a['4']['early'])
        self.assertIsNone(exchange(['early']*8,t,y,36))
        self.assertEqual(exchange(['early','late']*4,t,y,80)['1']['late'],1.0)


if __name__=='__main__':
    unittest.main()
