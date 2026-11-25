"""Runtime interface for the learned fusion model (ONNX Runtime - no PyTorch needed live).

    fi = FusionInference("models/fusion/fusion.onnx")      # reads fusion.onnx.json too
    r = fi.generate_unified_embedding(appearance, shape, pose, quality_metadata, camera_view)
    r["embedding"]       float32[out_dim], L2-normalised
    r["validity"]        {"appearance": bool, "shape": bool, "pose": bool, "colour": bool}
    r["quality"]         per-input quality 0..1
    r["model_version"]   compare before matching against a stored gallery embedding

Never compare embeddings whose model_version differs (see same_version()).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import features as FT


class FusionInference:
    def __init__(self, onnx_path, providers=None):
        import onnxruntime as ort
        self.path = Path(onnx_path)
        meta_path = Path(str(self.path) + ".json")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        if self.meta.get("layout") and self.meta["layout"] != FT.LAYOUT_VERSION:
            raise ValueError(f"{self.path.name}: built for feature layout {self.meta['layout']}, "
                             f"this code packs {FT.LAYOUT_VERSION} - re-export the model")
        if self.meta and not self.meta.get("parity_ok", False):
            raise ValueError(f"{self.path.name}: ONNX export failed its PyTorch parity check")
        self.model_version = self.meta.get("model_version", "unversioned")
        self.session = ort.InferenceSession(str(self.path), providers=providers or ["CPUExecutionProvider"])
        self._in = self.session.get_inputs()[0].name

    def embed_packed(self, x):
        x = np.asarray(x, np.float32)
        single = x.ndim == 1
        out = self.session.run(None, {self._in: x[None] if single else x})[0]
        return out[0] if single else out

    def generate_unified_embedding(self, appearance, shape, pose, quality_metadata, camera_view):
        """appearance: 512 OSNet vector or None
        shape: (vector4, quality) or None
        pose: {"keypoints": 17x3 box-relative px, "vector": 4, "quality": q} or None
        quality_metadata: {"box_w", "box_h", "blur", "upper_hex", "lower_hex", "distance"}
        camera_view: "front" / "back" / "side" / "unknown"
        """
        qm = quality_metadata or {}
        sv, sq = (shape if shape else (None, None))
        pose = pose or {}
        x, valid, q = FT.pack(appearance=appearance, shape=sv, shape_quality=sq,
                              keypoints=pose.get("keypoints"), box_w=qm.get("box_w"), box_h=qm.get("box_h"),
                              pose_ratio=pose.get("vector"), pose_quality=pose.get("quality"),
                              upper_hex=qm.get("upper_hex"), lower_hex=qm.get("lower_hex"), blur=qm.get("blur"),
                              view=camera_view or "unknown", distance=qm.get("distance", "medium"))
        return {"embedding": self.embed_packed(x), "validity": valid, "quality": q,
                "model_version": self.model_version}

    def same_version(self, other_version):
        return bool(other_version) and other_version == self.model_version
