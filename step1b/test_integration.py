"""Post-run integration checks on test-only audio. These tests do not train any arm."""
import unittest
import probe as p
from probe import torch,np,w


class RealInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model,_=p.frozen()
        gain,hist=w.calibration(p.TEST,12)
        samples=[]
        for t in range(2):
            sc=w.scene(p.TEST,12,t)
            wav=w.render(sc,sc.outcome)
            samples.append(w.hear(wav,gain,hist))
            hist=wav[-2*w.HOP:]
        cls.obs=p.tensor(cls.model.normalizer.transform(np.concatenate(samples)))
        with torch.inference_mode():
            cls.keys=cls.model.encode(cls.obs[None])[0]

    @torch.inference_mode()
    def test_recurrent_continuity(self):
        state=None
        actual=[]
        for frame in self.obs:
            current,state=self.model.model.encode(frame[None,None],state)
            actual.append(current[0,0])
        torch.testing.assert_close(torch.stack(actual),self.keys,atol=3e-6,rtol=2e-6)

    @torch.inference_mode()
    def test_fast_path_with_real_m2(self):
        # The last key is the constant bias feature. A one-shot perturbation to
        # the effective readout must not change surprise until its target arrives.
        t0=77
        def trace(change):
            queue=p.IssuedSurprise()
            keys=self.keys.cpu().numpy()
            observations=self.obs.cpu().numpy()
            prior=self.model.model.prototypes[0].cpu().numpy()
            readout=np.zeros(25)
            readout[-1]=.5
            scores=[]
            for t,obs in enumerate(observations):
                def update_and_issue(x):
                    delta=np.zeros_like(prior)
                    if t>=20:
                        k=self.keys[None,t-20:t-5]
                        target=self.obs[None,t-15:t,:32]
                        delta=(self.model.adapt(k,target,self.model.prior(k))[0].cpu().numpy()-prior)
                    if change and t==t0:
                        delta[-1,:]+=4.
                    return keys[t]@(prior+delta)
                surprise=queue.step(obs,update_and_issue)
                scores.append(np.dot(readout,np.r_[keys[t,34:-1],surprise]))
            return np.array(scores)
        a,b=trace(False),trace(True)
        np.testing.assert_array_equal(a[:5],0.)
        np.testing.assert_array_equal(np.flatnonzero(a!=b),[t0+5])

    @torch.inference_mode()
    def test_measured_history_causality(self):
        changed=self.obs.clone()
        changed[161:]=0
        torch.testing.assert_close(self.keys[:161],self.model.encode(changed[None])[0,:161],rtol=0,atol=0)


if __name__=='__main__':
    unittest.main()
