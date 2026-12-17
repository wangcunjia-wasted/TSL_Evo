import unittest
import probe as p
import selection as s
import run
from probe import np,torch,w


class Equivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base,cls.path=p.frozen()
        cls.data=p.stream(cls.base,p.TEST,0,1)
        cls.heads=p.initial(cls.data.latent)
        cls.gen=p.perturb(cls.heads[1],1)

    def test_frozen(self):
        run.preregister(self.path)
        self.assertFalse(any(a.requires_grad for a in self.base.model.parameters()))
        self.assertEqual(self.data.latent.shape,(1,16000,24))

    def test_sealed_separation(self):
        for seed in (851142,940123,610199):
            with self.assertRaises(ValueError):
                p.stream(self.base,seed,0,1)

    def test_unbiased_birth(self):
        (a,x),(b,y)=[p.forward(z,self.data.latent) for z in self.heads]
        self.assertTrue(torch.equal(a,b) and torch.equal(x,y))
        self.assertTrue(torch.equal(a>0,b>0))
        self.assertTrue(torch.all((a>0).sum(-1)==80))
        self.assertTrue((self.heads[1][:,409:601]==0).all())
        self.assertTrue((self.gen[8:,409:601]!=0).any(1).all())

    def test_antithetic_and_shared(self):
        kids=p.perturb(self.heads[0],1)
        np.testing.assert_array_equal(kids,self.gen[:,:209])
        np.testing.assert_allclose((kids[8::2]+kids[9::2])/2,np.repeat(kids[:8],2,0),atol=1e-6)
        self.assertEqual(kids.shape,(40,209))
        self.assertEqual(self.gen.shape,(40,602))

    def test_clipping(self):
        b=np.full((8,602),5,dtype=np.float32)
        b[:,601]=0
        kids=p.perturb(b,2)
        self.assertTrue(np.abs(kids[:,:601]).max()<=5)
        self.assertTrue((kids[:,601]<=0).all() and (kids[:,601]>=p.A_MIN).all())

    def test_filter_direct(self):
        x=p.tensor(np.random.default_rng(3).standard_normal((3,2,647,8)))
        rate=p.tensor([.005,.02,.5])
        y=p.leak(x,rate)
        expected=[]
        state=torch.zeros_like(x[:,:,0,:])
        for v in x.unbind(2):
            state=(1-rate[:,None,None])*state+rate[:,None,None]*v
            expected.append(state)
        torch.testing.assert_close(y,torch.stack(expected,2),rtol=1e-5,atol=3e-6)
        self.assertTrue(torch.equal(p.leak(x[:,:1],rate),y[:,:1]))

    def test_no_future_and_cross_round(self):
        x=self.data.latent[:,:640].clone()
        g=self.gen[8:16]
        a,z=p.forward(g,x)
        x[:,337:]*=-5
        b,y=p.forward(g,x)
        self.assertTrue(torch.equal(a[:,:,:337],b[:,:,:337]))
        self.assertTrue(torch.equal(z[:,:,:337],y[:,:,:337]))
        _,reset=p.forward(g,x[:,160:])
        self.assertFalse(torch.equal(z[:,:,160],reset[:,:,0]))

    def test_scalar_head(self):
        g=self.gen[8]
        x=self.data.latent[0,:333].cpu().numpy()
        rate=1/(1+np.exp(-g[601]))
        m=np.zeros(8)
        vals=[]
        for h in x:
            m=(1-rate)*m+rate*np.tanh(g[209:401].reshape(8,24)@h+g[401:409])
            z=h+g[409:601].reshape(24,8)@m
            vals.append(g[200:208]@np.tanh(g[:192].reshape(8,24)@z+g[192:200])+g[208])
        np.testing.assert_allclose(p.forward(g[None],self.data.latent[:,:333])[0].cpu()[0,0],
                                   vals,atol=2e-6)

    def test_chronological_predictions(self):
        # Injection affects predictions issued at t0 and therefore scores at t0+5.
        def read(inject):
            q=p.IssuedSurprise()
            weight=np.zeros((59,32))
            key=np.ones(59)
            scores=[]
            for t in range(15):
                def issue(_):
                    if inject and t==3:
                        weight[0,:]=2.
                    return key@weight
                surprise=q.step(np.zeros(34),issue)
                scores.append(1.5*surprise)
            q.clear()
            self.assertEqual(len(q.queue),0)
            return scores
        baseline,changed=read(False),read(True)
        self.assertEqual(changed[:8],baseline[:8])
        self.assertEqual(changed[8:], [6.]*7)

    def test_reference_ledger(self):
        class Replay:
            def __init__(self,flags):
                self.it=iter(flags)
            def step(self,obs):
                return w.Action.TRIGGER_NOW if next(self.it) else w.Action.IDLE
        y,r=self.data.outcome[0],self.data.release[0]
        full=p.forward(self.gen[8:9],self.data.latent)[0][0,0].cpu().numpy()>0
        for flags in (full,np.ones(p.LEN,bool),np.zeros(p.LEN,bool),
                      np.random.default_rng(2).random(p.LEN)<.013):
            stats=s.replay(flags,y,r)
            for fixed in (True,False):
                c=w.Collector(counterfactual=fixed)
                policy=Replay(flags)
                for i,t in enumerate(r):
                    w.round_step(c,policy,np.zeros((160,34)),int(t) if t>0 else None,i*160*w.HOP)
                if fixed:
                    self.assertEqual((c.energy-20)/100,stats['net'])
                    self.assertEqual((c.opens,c.blocked,c.hits),(stats['opens'],stats['rejected'],
                        stats['early_hits']+stats['late_hits']))
                else:
                    self.assertEqual((c.death,c.energy),(stats['death'],stats['live_end']))

    def test_perfect_oracle_ledger(self):
        fires=np.zeros((p.ROUNDS,w.FRAMES),bool)
        for i,t in enumerate(self.data.release[0]):
            if t>0:
                fires[i,round((t-.4*w.SR)/w.HOP)-1]=True
        row=s.summarize(fires.reshape(1,-1),self.data)
        self.assertEqual((row['early'],row['late'],row['false_open'],row['late_focus']),(1,1,0,1))

    def test_reserve_quotas(self):
        rows=[dict(net=-1,requests=0)]*8+[dict(net=-2,requests=f) for f in (1,4,38,100,500)]
        self.assertEqual(s.select(rows,False),list(range(8)))
        self.assertEqual(s.select(rows,True),[0,1,2,3,8,10,11,12])

    def test_gate(self):
        def fake(gain,hit):
            return [dict(nonzero=8,champion=dict(net=gain,opens=0 if hit==0 else 2,early=hit,late=0))]*5
        self.assertFalse(run.gate(dict(arms=[fake(-1,0),fake(-1,0)]))['advance'])
        self.assertTrue(run.gate(dict(arms=[fake(-1,0),fake(.1,.7)]))['advance'])


if __name__=='__main__':
    unittest.main()
