"""Build a standalone local comparison from recorded M0 maps. No network."""
import base64
import json
from pathlib import Path
import numpy as np
from observe import components, CUTOFF, FLOOR

BASE = Path(__file__).resolve().parent


def pack(folder):
    result = {}
    events = json.loads((BASE/folder/"patches.json").read_text())
    for key,row in events.items():
        with np.load(BASE/folder/(key+".npz")) as data:
            e,q = data["maps"].transpose(1,0,2,3)
            keep = np.array([components(m)[0]>0 for m in ((e>=FLOOR)&(q>=CUTOFF))])
            # Energy is log-quantized. The high bit of channel 2 is the exact mask.
            intensity = np.round(np.clip((np.log10(e+1e-10)+2.0)/3.5,0,1)*255)
            score = np.round(np.clip((q-.55)/.45,0,1)*127)+128*keep
            buf = np.stack([intensity,score],axis=-1).astype('uint8')
            result[key] = dict(m=base64.b64encode(buf.tobytes()).decode(),
                               e=np.round(data["energy"][9::5],3).tolist(),
                               summary=row[str(CUTOFF)])
            assert len(result[key]["e"])==len(buf)==139
    return result


if __name__=="__main__":
    data = {"moving":pack("pilot_m0"),"fixed":pack("pilot_fixed")}
    page = (BASE/"template.html").read_text(encoding="utf-8")
    (BASE/"M0_OCEAN.html").write_text(page.replace("__DATA__",json.dumps(data,separators=(",",":"))),encoding="utf-8")

