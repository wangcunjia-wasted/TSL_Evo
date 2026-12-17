import base64, io, json, re, sys, unittest
import numpy as np
import soundfile as sf
from library_ocean import ROOT, catalog, envelopes, PACKS
from fetch import path, manifest, verify, digest


class Checks(unittest.TestCase):
    def test_integrity(self):
        byid=catalog()
        self.assertEqual(len(byid),35)
        self.assertEqual(len({r['sha256'] for r in byid.values()}),35)
        for r in byid.values():
            f=ROOT/r['audio']
            self.assertEqual(digest(f),r['sha256'])
            info=sf.info(f)
            self.assertEqual((info.frames,info.samplerate,info.channels,info.subtype),(r['frames'],16000,1,'PCM_16'))
            self.assertGreater(r['peak'],0)
        for r in manifest():
            verify(path(r),r)
            self.assertEqual(digest(path(r)),byid[r['id']]['original_sha256'])

    def test_m0(self):
        sys.path.insert(0,str(ROOT.parent))
        import ocean
        for pack in PACKS:
            x=envelopes(pack,150,allow_events=(pack=='events'))
            self.assertEqual(x.shape,(150,6,32))
            self.assertTrue(np.all(np.isfinite(x)))
            np.testing.assert_allclose(x[25:50],envelopes(pack,25,25,True),atol=1e-8)
            drive=ocean.make_drive(10501,155,150,x)
            world=ocean.Ocean(True)
            for _ in range(155):
                world.advance(drive)
            self.assertGreater(world.energy,0)
            self.assertAlmostEqual(world.work-world.energy-world.dissipated,0,places=8)
            print(pack,'M0',world.max_residual,flush=True)

    def test_no_loop_or_implicit_event(self):
        with self.assertRaises(ValueError):envelopes('events',1)
        with self.assertRaises(ValueError):envelopes('events',10000,allow_events=True)
        with self.assertRaises(ValueError):envelopes(['dawn_32']*6,1)

    def test_previews(self):
        page=(ROOT/'SOUND_BANK.html').read_text('utf8')
        clips=re.findall('data-clip="([A-Za-z0-9+/=]+)"',page)
        self.assertEqual(len(clips),len(catalog()))
        for c in clips:
            a,rate=sf.read(io.BytesIO(base64.b64decode(c)))
            self.assertEqual(rate,16000)
            self.assertTrue(0<max(abs(a))<=.551)
            self.assertLessEqual(len(a),160000)


if __name__=='__main__':unittest.main()

