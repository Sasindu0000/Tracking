"""Phase 3 tests for the learned fusion model.   python -m unittest tests.test_fusion -v"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))   # the fusion training package
from fusion import features as FT  # noqa: E402
from fusion.model import FusionConfig, HybridFusionNet, load_checkpoint, save_checkpoint  # noqa: E402


def _sample(rng, **over):
    kw = dict(appearance=rng.normal(size=512), shape=rng.random(4) * 2, shape_quality=0.8,
              keypoints=np.c_[rng.random((17, 2)) * [100, 250], 0.5 + 0.5 * rng.random(17)], box_w=100, box_h=250,
              pose_ratio=rng.random(4) * 2, pose_quality=0.7, upper_hex="#655c80", lower_hex="#223432",
              blur=120, view="front", distance="near")
    kw.update(over)
    return FT.pack(**kw)


class PackTests(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(FT.INPUT_DIM, 512 + 4 + 51 + 4 + 6 + 4 + 5 + 4 + 3)
        x, valid, q = _sample(np.random.default_rng(0))
        self.assertEqual(x.shape, (FT.INPUT_DIM,))
        self.assertTrue(all(valid.values()))
        a, b = FT.LAYOUT["appearance"]
        self.assertAlmostEqual(float(np.linalg.norm(x[a:b])), 1.0, places=5)

    def test_invalid_branches_are_flagged_and_zeroed(self):
        rng = np.random.default_rng(1)
        few_kp = np.zeros((17, 3)); few_kp[:3, 2] = 0.9          # only 3 confident keypoints
        x, valid, _ = _sample(rng, appearance=None, shape=None, keypoints=few_kp, upper_hex=None, lower_hex=None)
        self.assertEqual(valid, dict.fromkeys(FT.BRANCHES, False))
        for name in ("appearance", "shape", "keypoints", "colour"):
            a, b = FT.LAYOUT[name]
            self.assertFalse(x[a:b].any(), name)

    def test_nan_appearance_is_invalid(self):
        _, valid, _ = _sample(np.random.default_rng(2), appearance=np.full(512, np.nan))
        self.assertFalse(valid["appearance"])


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.rng = np.random.default_rng(0)
        self.net = HybridFusionNet().eval()

    def _x(self, n=8, **over):
        return torch.from_numpy(np.stack([_sample(self.rng, **over)[0] for _ in range(n)]))

    def test_output_shape_and_norm(self):
        y = self.net(self._x())
        self.assertEqual(tuple(y.shape), (8, 256))
        np.testing.assert_allclose(y.norm(dim=1).detach().numpy(), 1.0, atol=1e-5)

    def test_configurable_dim(self):
        net = HybridFusionNet(FusionConfig(out_dim=128)).eval()
        self.assertEqual(tuple(net(self._x(2)).shape), (2, 128))

    def test_junk_in_invalid_branch_cannot_change_output(self):
        """The validity mask must fully isolate a missing branch."""
        x = self._x(4)
        for i, name in enumerate(FT.BRANCHES):
            xa = x.clone()
            va, _ = FT.LAYOUT["valid"]
            xa[:, va + i] = 0.0                                   # branch marked invalid
            parts = {"appearance": ["appearance"], "shape": ["shape"], "pose": ["keypoints", "pose_ratio"],
                     "colour": ["colour"]}[name]
            xb = xa.clone()
            for p in parts:
                a, b = FT.LAYOUT[p]
                xb[:, a:b] = torch.randn(4, b - a) * 50            # junk
            with torch.no_grad():
                torch.testing.assert_close(self.net(xa), self.net(xb), msg=name)

    def test_all_missing_still_finite(self):
        x = torch.from_numpy(np.stack([FT.pack()[0] for _ in range(3)]))
        self.assertTrue(torch.isfinite(self.net(x)).all())

    def test_learns_identities(self):
        """Gradients flow: a few steps on synthetic identities separate them."""
        rng = np.random.default_rng(3)
        ids = 6
        protos = [rng.normal(size=512) for _ in range(ids)]
        X, Y = [], []
        for k in range(ids):
            for _ in range(16):
                X.append(_sample(rng, appearance=protos[k] + rng.normal(scale=1.5, size=512),
                                 view=FT.VIEWS[rng.integers(3)])[0])
                Y.append(k)
        X, Y = torch.from_numpy(np.stack(X)), torch.tensor(Y)
        net = HybridFusionNet(num_classes=ids)
        opt = torch.optim.Adam(net.parameters(), 1e-3)

        def gap():
            net.eval()
            with torch.no_grad():
                e = net(X)
            s = e @ e.T
            same = (Y[:, None] == Y[None, :]) & ~torch.eye(len(Y), dtype=bool)
            return float(s[same].mean() - s[~same & ~torch.eye(len(Y), dtype=bool)].mean())

        before = gap()
        for _ in range(60):
            net.train()
            _, _, logits = net(X, return_logits=True)
            loss = torch.nn.functional.cross_entropy(logits, Y)
            opt.zero_grad(); loss.backward(); opt.step()
        self.assertGreater(gap(), before + 0.2)


class ExportTests(unittest.TestCase):
    def test_checkpoint_onnx_parity_and_inference(self):
        from fusion.export_onnx import export
        from fusion.inference import FusionInference
        with tempfile.TemporaryDirectory() as d:
            torch.manual_seed(0)
            net = HybridFusionNet(num_classes=5)
            # non-trivial BN stats / gates so parity is a real check
            net.train()
            with torch.no_grad():
                net(torch.from_numpy(np.stack([_sample(np.random.default_rng(i))[0] for i in range(32)])))
            ck = Path(d) / "f.pt"
            save_checkpoint(ck, net)
            meta = export(ck, Path(d) / "f.onnx")
            self.assertTrue(meta["parity_ok"], meta)
            self.assertEqual(meta["out_dim"], 256)
            fi = FusionInference(Path(d) / "f.onnx")
            rng = np.random.default_rng(9)
            kp = np.c_[rng.random((17, 2)) * [100, 250], np.full(17, 0.9)]
            r = fi.generate_unified_embedding(rng.normal(size=512), (rng.random(4), 0.8),
                                              {"keypoints": kp, "vector": rng.random(4), "quality": 0.8},
                                              {"box_w": 100, "box_h": 250, "blur": 100, "upper_hex": "#ff0000",
                                               "distance": "far"}, "back")
            self.assertEqual(r["embedding"].shape, (256,))
            self.assertAlmostEqual(float(np.linalg.norm(r["embedding"])), 1.0, places=4)
            self.assertTrue(all(r["validity"].values()))
            self.assertTrue(fi.same_version(meta["model_version"]))
            self.assertFalse(fi.same_version("hybrid-fusion-other"))
            # the reloaded PyTorch model agrees with the ONNX runtime
            net2, _ = load_checkpoint(ck)
            x = FT.pack(appearance=rng.normal(size=512))[0]
            with torch.no_grad():
                ref = net2(torch.from_numpy(x[None]))[0].numpy()
            np.testing.assert_allclose(fi.embed_packed(x), ref, atol=1e-4)
            # a model built for another feature layout is refused
            meta["layout"] = "L0-old"
            Path(d, "f.onnx.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                FusionInference(Path(d) / "f.onnx")


if __name__ == "__main__":
    unittest.main()
