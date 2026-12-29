"""Fast CPU checks for timing, direction and clip integrity."""

import unittest, json
import torch, numpy as np
from pathlib import Path
from archive import restore, digest
from network import kinematics, project


class Checks(unittest.TestCase):
    def test_velocity(self):
        h = torch.arange(-19.0, 1.0).view(1, 20, 1) * torch.tensor([2.0, -0.1])
        pred = project(h, torch.zeros(1, 16))
        torch.testing.assert_close(pred[0, -1], torch.tensor([80.0, -4.0]))
        self.assertEqual(kinematics(h).shape, (1, 50))

    def test_archive(self):
        d = dict(
            x=np.random.default_rng(0).integers(0, 256, (8, 64, 192, 3), dtype="u1"),
            h=np.zeros((1, 20, 2), dtype="f"),
            y=np.zeros((1, 8, 2), dtype="f"),
            ix=np.arange(8).reshape(1, 8),
            ts=np.arange(8) * 250000,
        )
        b = d["x"].copy()
        b[:, :, 1:] -= d["x"][:, :, :-1]
        row = {k: d[k].tobytes() for k in ("h", "y", "ix", "ts")}
        row.update(rgb_delta=b.tobytes(), sha256=digest(d))
        for k, val in restore(row).items():
            np.testing.assert_array_equal(val, d[k])
        row["sha256"] = "invalid"
        with self.assertRaises(AssertionError):
            restore(row)

    def test_protocol(self):
        m = json.loads(Path("benchmark/manifest.json").read_text())
        v2 = json.loads(Path("v2.json").read_text())
        seen = set()
        for split, entry in m.items():
            self.assertTrue(seen.isdisjoint(entry["recordings"]))
            seen.update(entry["recordings"])
            self.assertEqual(
                set(entry["recordings"]), {x.split("-")[0] for x in entry["clips"]}
            )
            if split in ("test", "fresh", "validation"):
                self.assertEqual(set(entry["clips"]), set(v2[split]["clips"]))
                self.assertEqual(entry["windows"], v2[split]["windows"])
        self.assertTrue(seen.intersection(v2["train"]["recordings"]))
        self.assertTrue(
            set(m["challenge"]["recordings"]).isdisjoint(
                {k for a in v2.values() for k in a["recordings"]}
            )
        )


if __name__ == "__main__":
    unittest.main()
