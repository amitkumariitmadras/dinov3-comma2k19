import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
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
        if key not in anchors:
            return []
        jobs = [(np.argmin(abs(t - us / 1e6)), us) for us in anchors[key]]
    else:
        jobs = [
            (t.searchsorted(x), None)
            for x in np.arange(t[0] + 2.1, t[-1] - 4.1, stride)
        ]
    frames = {}
    need = {i + j for i, _ in jobs for j in [-10, -2, -1, 0]}
    with av.open(io.BytesIO(read("video.hevc")), format="hevc") as video:
        video.streams.video[0].thread_count = 1
        for j, frame in enumerate(video.decode(video=0)):
            if j in need:
                frames[j] = frame.reformat(
                    width=320, height=160, format="rgb24"
                ).to_ndarray()
    if j + 1 != len(t):
        raise ValueError("alignment")
    out = []
    for i, us in jobs:
        times = t[i] + np.arange(-19, 41) / 10
        pos = np.stack([np.interp(times, t, x) for x in p.T], axis=1)
        xyz = world_to_body[i].apply(pos - p[i]) @ AXES
        if np.max(np.linalg.norm(np.diff(xyz, axis=0), axis=1)) > 6:
            continue
        ids = np.array([i - 10, i - 2, i - 1, i])
        if us is not None:
            assert round(t[i] * 1e6) == us
        out.append(
            (
                np.stack([frames[j] for j in ids]),
                xyz[:20, :2],
                xyz[24::5, :2],
                np.rint(t[ids] * 1e6).astype("int64"),
            )
        )
    return out


from concurrent.futures import ProcessPoolExecutor

root = Path(os.environ["V"])
old = Path(os.environ["O"])
splits = json.loads(Path("split.json").read_text())["splits"]
anchors = {}
held = set()
for split in ("validation", "test"):
    held.update(splits[split]["recordings"])
    for row in pq.read_table(
        old / "data" / f"{split}.parquet", columns=["clip", "time_us"]
    ).to_pylist():
        anchors.setdefault(row["clip"], []).append(row["time_us"])


def process(job):
    path, prefix, key = job
    dest = root / "parts" / (key + ".npz")
    if dest.exists():
        return 0
    try:
        with zipfile.ZipFile(path) as z:
            rows = convert(
                lambda n: z.read(prefix + n),
                key,
                0.5 if path.name == "Chunk_3.zip" else 1.0,
            )
    except (ValueError, av.error.FFmpegError, KeyError) as e:
        print("skip", key, e)
        return 0
    if not rows:
        return 0
    x, h, y, t = map(np.stack, zip(*rows))
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, x=x, h=h.astype("f"), y=y.astype("f"), t=t)
    tmp.replace(dest)
    return len(x)


if __name__ == "__main__":
    import sys

    for ch in sys.argv[1:]:
        path = (
            Path(os.environ["HF_HOME"])
            / "hub/datasets--commaai--comma2k19/snapshots"
            / REV
            / f"raw_data/Chunk_{ch}.zip"
        )
        jobs = []
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if not name.endswith("/video.hevc"):
                    continue
                prefix = name[:-10]
                group = hashlib.sha256(prefix.split("/")[-3].encode()).hexdigest()[:16]
                key = group + "-" + prefix.split("/")[-2]
                if group not in held or key in anchors:
                    jobs.append((path, prefix, key))
        (root / f"chunk{ch}.json").write_text(json.dumps([key for _, _, key in jobs]))
        print(ch, len(jobs))
        with ProcessPoolExecutor(10) as pool:
            count = 0
            for i, n in enumerate(pool.map(process, jobs)):
                count += n
                if i % 20 == 0:
                    print(ch, i, count)
        print("done", ch, count)
