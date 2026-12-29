"""Build the exact V2 inputs for the new holdout from source video."""

import hashlib
import io
import os
import sys
import zipfile
import json
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor

root = Path(os.environ["R"])
v2 = Path(os.environ["V"])


def prepare(job):
    import av

    archive, prefix, key = job
    with np.load(root / "parts" / (key + ".npz")) as arr:
        anchor = arr["ts"][arr["ix"][:, -1]]
    with zipfile.ZipFile(archive) as z:
        t = np.rint(
            np.load(
                io.BytesIO(z.read(prefix + "global_pose/frame_times")),
                allow_pickle=False,
            ).flatten()
            * 1e6
        ).astype("int64")
        ids = t.searchsorted(anchor)
        np.testing.assert_array_equal(t[ids], anchor)
        ix = ids[:, None] + np.array([-10, -2, -1, 0])
        wanted = set(ix.flatten())
        x = {}
        with av.open(io.BytesIO(z.read(prefix + "video.hevc")), format="hevc") as video:
            video.streams.video[0].thread_count = 1
            for j, frame in enumerate(video.decode(video=0)):
                if j in wanted:
                    x[j] = frame.reformat(
                        width=320, height=160, format="rgb24"
                    ).to_ndarray()
        assert j + 1 == len(t)
        np.save(
            root / "reference" / (key + ".npy"), np.stack([x[i] for i in ix.flatten()])
        )
    print("ready", key)


def score(keys):
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(Path(os.environ["V2_CODE"]).resolve()))
    from model import Predictor
    from extract import encoder, features

    net = encoder()
    heads = []
    for seed in (42, 43, 44):
        head = Predictor("temporal")
        head.load_state_dict(load_file(v2 / "final" / f"temporal-{seed}.safetensors"))
        heads.append(head.cuda().eval())
    errors = []
    ids = []
    with torch.no_grad():
        for k in keys:
            x = torch.from_numpy(np.load(root / "reference" / (k + ".npy")))
            z = torch.cat([features(net, b.cuda()) for b in x.split(64)]).reshape(
                -1, 4, 3, 768
            )
            with np.load(root / "parts" / (k + ".npz")) as d:
                p = torch.stack(
                    [m(torch.tensor(d["h"], device="cuda"), z) for m in heads]
                ).mean(0)
                errors.append((p.cpu() - torch.tensor(d["y"])).norm(dim=2).numpy())
                ids.extend([k.split("-")[0]] * len(p))
    err = np.concatenate(errors)
    by = {
        g: [
            float(err[np.array(ids) == g].mean()),
            float(err[np.array(ids) == g, -1].mean()),
        ]
        for g in sorted(set(ids))
    }
    result = dict(
        ADE=float(err.mean()),
        FDE=float(err[:, -1].mean()),
        windows=len(err),
        by_recording=by,
    )
    (root / "v2-challenge.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    source = root / "manifest.json"
    if not source.exists():
        source = root / "challenge-keys.json"
    keys = json.loads(source.read_text())["challenge"]["clips"]
    if sys.argv[1] == "score":
        score(keys)
    else:
        (root / "reference").mkdir(exist_ok=True)
        archive = next(
            (
                Path(os.environ["HF_HOME"])
                / "hub/datasets--commaai--comma2k19/snapshots/4bff77c7254c654c28d4c2726186b4e825adccee/raw_data"
            ).glob("Chunk_5.zip")
        )
        jobs = []
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.endswith("/video.hevc"):
                    key = (
                        hashlib.sha256(name.split("/")[-3].encode()).hexdigest()[:16]
                        + "-"
                        + name.split("/")[-2]
                    )
                    if key in keys:
                        jobs.append((archive, name[:-10], key))
        assert len(jobs) == len(keys)
        with ProcessPoolExecutor(10) as pool:
            list(pool.map(prepare, jobs))
