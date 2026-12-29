import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import av
import numpy as np
from scipy.spatial.transform import Rotation

SOURCE = "commaai/comma2k19"
REV = "4bff77c7254c654c28d4c2726186b4e825adccee"
AXES = np.diag([1.0, -1.0, -1.0])


def convert(read, key, stride):
    t, p, q = [
        np.load(io.BytesIO(read("global_pose/frame_" + k)), allow_pickle=False).astype(
            float
        )
        for k in ("times", "positions", "orientations")
    ]
    t = t.flatten()
    if (
        p.shape != (len(t), 3)
        or q.shape != (len(t), 4)
        or len(t) < 200
        or not all(np.isfinite(x).all() for x in (p, q, t))
        or np.any(np.diff(t) <= 0)
        or np.max(np.diff(t)) > 0.2
        or np.min(np.linalg.norm(q, axis=1)) < 0.9
    ):
        raise ValueError("pose quality")
    r = Rotation.from_quat(q, scalar_first=True)
    # Confirm quaternion direction from moving frames, ignoring near-stationary noise.
    d = np.diff(p, axis=0)
    m = np.linalg.norm(d, axis=1)
    moving = m > 0.15
    if moving.sum() < 100:
        raise ValueError("too little motion")
    scores = [
        np.median(rot[:-1].apply(d)[moving, 0] / m[moving]) for rot in (r, r.inv())
    ]
    if max(scores) < 0.9 or abs(scores[0] - scores[1]) < 0.05:
        raise ValueError("ambiguous orientation")
    world_to_body = r if scores[0] > scores[1] else r.inv()
    group = key.split("-")[0]
    if group in held:
        with np.load(v / "features" / (key + ".npz")) as f:
            us = f["t"][:, -1]
            jobs = [int(np.argmin(abs(t - u / 1e6))) for u in us]
            np.testing.assert_array_equal(np.rint(t[jobs] * 1e6), us)
    else:
        jobs = range(
            max(35, t.searchsorted(t[0] + 2.1)), t.searchsorted(t[-1] - 4.1), 5
        )
    rows = []
    for i in jobs:
        if i < 35 or t[i] - 1.9 < t[0] or t[i] + 4 > t[-1]:
            continue
        times = t[i] + np.arange(-19, 41) / 10
        pos = np.stack([np.interp(times, t, x) for x in p.T], axis=1)
        xyz = world_to_body[i].apply(pos - p[i]) @ AXES
        if np.max(np.linalg.norm(np.diff(xyz, axis=0), axis=1)) > 6:
            continue
        rows.append((i, xyz[:20, :2], xyz[24::5, :2]))
    if not rows:
        return
    ids, h, y = map(np.stack, zip(*rows))
    if group in held:
        with np.load(v / "features" / (key + ".npz")) as f:
            for a, n in [(h, "h"), (y, "y")]:
                np.testing.assert_allclose(a, f[n], atol=0.0001)
    idx = ids[:, None] + np.arange(-35, 1, 5)
    use = np.unique(idx)
    need = set(use)
    images = []
    with av.open(io.BytesIO(read("video.hevc")), format="hevc") as video:
        video.streams.video[0].thread_count = 1
        for j, frame in enumerate(video.decode(video=0)):
            if j in need:
                rgb = frame.reformat(width=192, height=96, format="rgb24").to_ndarray()
                images.append(rgb[16:80].copy())
    if j + 1 != len(t):
        raise ValueError("alignment")
    return dict(
        x=np.stack(images),
        ix=np.searchsorted(use, idx),
        h=h.astype("f"),
        y=y.astype("f"),
        ts=np.rint(t[use] * 1e6).astype("int64"),
    )


from concurrent.futures import ProcessPoolExecutor
import sys

root = Path(os.environ["R"])
v = Path(os.environ["V"])
ref = json.loads(Path("v2.json").read_text())
held = {g: s for s in ("validation", "test", "fresh") for g in ref[s]["recordings"]}
clips = {c for s in ("validation", "test", "fresh") for c in ref[s]["clips"]}


def process(job):
    path, prefix, key = job
    dest = root / "parts" / (key + ".npz")
    if dest.exists():
        return 0
    try:
        with zipfile.ZipFile(path) as z:
            d = convert(lambda n: z.read(prefix + n), key, None)
    except (ValueError, av.error.FFmpegError, KeyError) as e:
        if key in clips:
            raise
        print("skip", key, e)
        return 0
    if not d:
        return 0
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, **d)
    tmp.replace(dest)
    return len(d["h"])


if __name__ == "__main__":
    import time

    for ch in sys.argv[1:]:
        path = (
            Path(os.environ["HF_HOME"])
            / "hub/datasets--commaai--comma2k19/snapshots"
            / REV
            / f"raw_data/Chunk_{ch}.zip"
        )
        for _ in range(240):
            if path.exists():
                break
            time.sleep(10)
        jobs = []
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if not name.endswith("/video.hevc"):
                    continue
                prefix = name[:-10]
                group = hashlib.sha256(prefix.split("/")[-3].encode()).hexdigest()[:16]
                key = group + "-" + prefix.split("/")[-2]
                if group not in held or key in clips:
                    jobs.append((path, prefix, key))
        (root / f"chunk{ch}.json").write_text(json.dumps([key for _, _, key in jobs]))
        jobs.sort(key=lambda j: j[2] not in clips)
        print("start", ch, len(jobs))
        with ProcessPoolExecutor(int(os.getenv("WORKERS", "10"))) as pool:
            n = 0
            for i, k in enumerate(pool.map(process, jobs)):
                n += k
                if i % 25 == 0:
                    print(ch, i, n)
        print("done", ch, n)
