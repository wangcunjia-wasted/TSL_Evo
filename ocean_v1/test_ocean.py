import unittest
import numpy as np
from ocean import BANDS, N, SUB, LOSS, Ocean, power, make_drive
from fixed import freeze
from observe import components, track
from simulate import persistence


class Physics(unittest.TestCase):
    def test_silence(self):
        w = Ocean(True, size=6)
        for _ in range(20):
            w.step()
        self.assertEqual(w.energy,0)

    def test_identical_input_and_no_future(self):
        a = make_drive(9,15,12)
        b = make_drive(9,15,12)
        self.assertEqual(a.digest,b.digest)
        self.assertFalse(np.any(a.force[12*SUB:]))
        b.force[6*SUB:]*=-1
        w,v = Ocean(True),Ocean(True)
        for _ in range(6):
            np.testing.assert_array_equal(w.advance(a),v.advance(b))
        self.assertFalse(np.array_equal(w.advance(a),v.advance(b)))

    def test_cancellation_and_order(self):
        w = Ocean(True,size=8)
        f = np.ones((1,BANDS),complex)
        w.step(np.array([1,1]), np.vstack([f,-f]))
        self.assertEqual(w.work,0.)
        a,b = Ocean(True,size=8), Ocean(True,size=8)
        a.step(np.array([0,0,3]), np.vstack([f,f*2j,f]))
        b.step(np.array([0,3,0]), np.vstack([f*2j,f,f]))
        np.testing.assert_array_equal(a.z,b.z)
        self.assertAlmostEqual(a.work,6*BANDS)

    def test_light_cone(self):
        for mix in (False,True):
            w = Ocean(mix,size=12)
            y,x = np.indices((12,12))
            dist = np.minimum(y,12-y) + np.minimum(x,12-x)
            for i in range(1,6):
                if i == 1:
                    w.step(np.array([0]),np.ones((1,BANDS)))
                else:
                    w.step()
                self.assertFalse(w.z[(dist>i).ravel()].any())

    def test_conservation_and_decay(self):
        for mix in (False,True):
            for decay in (0,LOSS):
                w = Ocean(mix, size=6,loss=decay)
                w.step(np.array([7]),np.ones((1,BANDS)))
                for _ in range(199):
                    w.step()
                self.assertAlmostEqual(w.energy,BANDS*(1-decay)**200,places=10)
                self.assertAlmostEqual(w.energy+w.dissipated,w.work,places=10)

    def test_linear_control(self):
        def impulse(mix,strength):
            w = Ocean(mix,size=6)
            f = np.zeros((1,BANDS))
            f[0,6] = strength
            w.step(np.array([0]),f)
            return w.z
        np.testing.assert_allclose(impulse(False,3),3*impulse(False,1))
        self.assertFalse(np.allclose(impulse(True,3),3*impulse(True,1)))
        self.assertTrue(np.any(impulse(True,1)[:,7]))

    def test_fixed_source(self):
        d = make_drive(5,50,40)
        locked = freeze(d)
        np.testing.assert_allclose(np.sum(power(d.force),axis=2),
                                   np.sum(power(locked.force),axis=2),atol=1e-15)
        np.testing.assert_allclose(d.force[0],locked.force[0],atol=1e-15)
        self.assertTrue(np.all(locked.indices==locked.indices[0]))

    def test_spectral_drive(self):
        envelope = np.zeros((10,6,BANDS))
        envelope[:3,:,8] = 1
        d = make_drive(3,18,10,envelope)
        np.testing.assert_allclose(power(d.force[:12,:,:,8]).sum(2),1.)
        self.assertFalse(np.any(d.force[12:]))


class Maps(unittest.TestCase):
    def test_torus(self):
        m = np.zeros((N,N),bool)
        m[np.ix_([0,-1],[0,-1])] = True
        m[15,15] = True
        _,a = components(m)
        self.assertEqual(a.tolist(),[4])

    def test_hold(self):
        v = np.eye(2)
        np.testing.assert_allclose(persistence(v,v),1)
        np.testing.assert_allclose(persistence(v,v[::-1]),0)
        np.testing.assert_allclose(persistence(v*0,v*0),0)

    def test_move(self):
        frames = []
        for i in range(10):
            m = np.zeros((16,16),bool)
            m[1:5,1:5] = True
            frames.append(components(np.roll(m,i-4,axis=0)))
        r = track(frames)
        self.assertEqual(r["move"],1)
        self.assertEqual(r["longest_s"],2.)
        self.assertEqual(track([frames[0]]*10)["move"],0)

    def test_merge_split_and_loss(self):
        a = np.zeros((16,16),bool)
        a[2:5,1:4] = a[2:5,5:8] = True
        b = a.copy()
        b[2:5,4] = True
        blank = components(np.zeros_like(a))
        result = track([components(a)]*3+[components(b)]*3+
                       [components(a)]*3+[blank]*3)
        self.assertEqual([result[k] for k in ("merge","split","lost")],[1,1,2])


if __name__ == "__main__":
    unittest.main()

