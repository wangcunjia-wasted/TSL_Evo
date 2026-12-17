"""Read-only toroidal patch tracking. No thresholds are fed into ocean.py."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label

CUTOFF = .83
FLOOR = .05
MIN_AREA = 4
DT = .2


def components(mask):
    """Four-neighbour connectivity with union at both periodic seams."""
    labels, num = label(mask)
    parent = list(range(num+1))

    def root(i):
        while i != parent[i]:
            i = parent[i]
        return i

    for arr in (labels, labels.T):
        for a,b in zip(arr[0], arr[-1]):
            if a and b:
                parent[root(a)] = root(b)
    raw = np.array([root(i) for i in parent])[labels]
    raw = raw.ravel()
    area = np.bincount(raw, minlength=num+1)
    area[0] = 0
    valid = np.flatnonzero(area >= MIN_AREA)
    ids = np.zeros(num+1, int)
    ids[valid] = np.arange(1,len(valid)+1)
    return ids[raw].reshape(mask.shape), area[valid]


def links(prev, curr):
    """At least two shared cells, >=35% of smaller region and IoU >=0.1."""
    x,a = prev
    y,b = curr
    n = len(b)+1
    overlap = np.bincount((x*n+y).ravel(), minlength=(len(a)+1)*n).reshape(-1,n)[1:,1:]
    iou = overlap/np.maximum(1,a[:,None]+b-overlap)
    ok = (overlap >= 2) & (overlap >= .35*np.minimum(a[:,None],b)) & (iou>=.1)
    return np.argwhere(ok), iou


def center(frame, index):
    n = frame.shape[0]
    z = np.exp(2j*np.pi*np.array(np.where(frame==index+1))/n).mean(axis=1)
    # Indeterminate centroids, including near-global blobs, cannot imply travel.
    if min(abs(z)) < .3:
        return None
    return np.angle(z)*n/(2*np.pi)


def track(frames):
    """One-to-one tracks use greedy intersection-over-union; events use all links."""
    n = frames[0][0].shape[0]
    tracks = []
    prev_ids = {}
    incoming, outgoing = [], []
    for t,(frame,areas) in enumerate(frames):
        ids = {}
        inc = [[] for _ in areas]
        if t:
            edges, iou = links(frames[t-1],frames[t])
            out = [[] for _ in frames[t-1][1]]
            used = set()
            for i,j in sorted(edges.tolist(),key=lambda ij:-iou[tuple(ij)]):
                inc[j].append(i)
                out[i].append(j)
                if i not in used and j not in ids:
                    ids[j] = prev_ids[i]
                    used.add(i)
            outgoing.append(out)
        incoming.append(inc)
        for j in range(len(areas)):
            if j not in ids:
                ids[j] = len(tracks)
                tracks.append([])
            tracks[ids[j]].append((t,j))
        prev_ids = ids
    outgoing.append([[] for _ in frames[-1][1]])
    events = {k:[] for k in ("merge","split","lost","move")}
    for t in range(2,len(frames)-2):
        for j,ins in enumerate(incoming[t]):
            outs = outgoing[t][j]
            if outs and sum(bool(incoming[t-1][p]) for p in ins)>=2:
                events["merge"].append([t,j])
            if ins and sum(bool(outgoing[t+1][q]) for q in outs)>=2:
                events["split"].append([t,j])
            if not outs and any(incoming[t-1][p] for p in ins):
                events["lost"].append([t,j])
    stable = [tr for tr in tracks if len(tr)>=5]
    for tr in stable:
        # Count motion within continuous one-to-one intervals only.
        start = None
        for t,j in tr:
            c = center(frames[t][0],j)
            if c is None or len(incoming[t][j])!=1 or len(outgoing[t][j])!=1:
                start = None
                continue
            if start is None:
                start, base = t,c
            dist = np.linalg.norm((c-base+n/2)%n-n/2)
            if t-start>=3 and dist>=2:
                events["move"].append([t,j])
                break
    sizes = [int(s) for _,areas in frames for s in areas]
    return dict(count=len(tracks), lasting_1s=len(stable),
                longest_s=round(max(map(len,tracks),default=0)*DT,2),
                median_area=float(np.median(sizes)) if sizes else 0,
                largest_area=max(sizes,default=0),
                fraction=sum(sizes)/(n*n*len(frames)),
                **{k:len(v) for k,v in events.items()},
                first_s={k:round(2+min(v)[0]*DT,2) for k,v in events.items() if v})


def diagnostics(maps, threshold):
    frames = [components((e>=FLOOR)&(score>=threshold)) for e,score in maps]
    obs = track(frames)
    rng = np.random.default_rng(105)
    null = [track([frames[i] for i in rng.permutation(len(frames))]) for _ in range(5)]
    obs["shuffled_median"] = {k:float(np.median([a[k] for a in null]))
        for k in ("lasting_1s","longest_s","merge","split","lost","move")}
    return obs


def main(path):
    p = json.loads((path/"physics.json").read_text(encoding="utf8"))
    cfg = p["config"]
    rows = {}
    for key, row in p["rows"].items():
        name = key+".npz"
        if hashlib.sha256((path/name).read_bytes()).hexdigest()!=p["sha256"][name]:
            raise ValueError("map checksum mismatch")
        if row["drive"]!=p["rows"][key.rsplit("_",1)[0]+"_linear"]["drive"]:
            raise ValueError("unpaired forcing")
        maps = np.load(path/name)["maps"]
        ts = cfg["first_map_s"]+np.arange(len(maps))*DT
        valid = maps[(ts>=2-1e-8)&(ts<=cfg["on"]+1e-8)]
        rows[key] = {str(t):diagnostics(valid,t) for t in (CUTOFF,.80,.86)}
        a = rows[key][str(CUTOFF)]
        print(key,*(a[k] for k in ("lasting_1s","longest_s","merge","split","lost","move")),
              round(a["fraction"],3),a["shuffled_median"]["longest_s"],flush=True)
    (path/"patches.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path",type=Path)
    main(parser.parse_args().path)
