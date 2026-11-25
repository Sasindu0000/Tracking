"""Export a trained fusion checkpoint to ONNX and verify it matches PyTorch.

    python -m fusion.export_onnx --ckpt models/fusion/fusion.pt --out models/fusion/fusion.onnx

Writes <out> and <out>.json (model_version, input layout, out_dim, parity result).
Fails (exit 1) when the ONNX output differs from PyTorch by more than --tol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fusion import features as FT  # noqa: E402
from fusion.model import ExportWrapper, load_checkpoint  # noqa: E402

OPSET = 13


def random_inputs(n=64, seed=0):
    """Realistic packed inputs, including rows with missing branches."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        drop = rng.random(4) < 0.3
        kp = np.c_[rng.random((17, 2)), rng.random(17)]
        x, _, _ = FT.pack(appearance=None if drop[0] else rng.normal(size=512),
                          shape=None if drop[1] else rng.random(4) * 2, shape_quality=0.7,
                          keypoints=None if drop[2] else kp, pose_ratio=rng.random(4) * 2, pose_quality=0.6,
                          upper_hex=None if drop[3] else "#655c80", lower_hex="#223432", blur=150, box_h=250,
                          view=FT.VIEWS[i % 4], distance=FT.DISTANCES[i % 3])
        rows.append(x)
    return np.stack(rows).astype(np.float32)


def export(ckpt, out, tol=1e-4):
    net, _ = load_checkpoint(ckpt)
    wrap = ExportWrapper(net).eval()
    dummy = torch.from_numpy(random_inputs(2))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrap, dummy, str(out), input_names=["features"], output_names=["embedding"],
                      dynamic_axes={"features": {0: "batch"}, "embedding": {0: "batch"}},
                      opset_version=OPSET, do_constant_folding=True, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    x = random_inputs(64, seed=1)
    with torch.no_grad():
        ref = wrap(torch.from_numpy(x)).numpy()
    got = sess.run(None, {"features": x})[0]
    diff = float(np.abs(ref - got).max())
    digest = hashlib.sha1(out.read_bytes()).hexdigest()[:10]
    meta = {"model_version": net.cfg.version(digest), "onnx_sha1": digest, "input_dim": FT.INPUT_DIM,
            "layout": FT.LAYOUT_VERSION, "out_dim": net.cfg["out_dim"], "opset": OPSET,
            "parity_max_abs_diff": diff, "parity_ok": diff <= tol}
    Path(str(out) + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=1e-4)
    a = ap.parse_args(argv)
    meta = export(a.ckpt, a.out, a.tol)
    print(json.dumps(meta, indent=2))
    return 0 if meta["parity_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
