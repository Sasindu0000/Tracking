"""Learned Hybrid Identity Fusion network (PyTorch).

Input: ONE packed vector (fusion.features.pack, INPUT_DIM floats). Output: an
L2-normalised `out_dim` (default 256) person embedding. Face embeddings are never
part of it.

    appearance 512 ─ proj ─┐
    shape 4        ─ proj ─┤  each branch -> d_branch; an INVALID branch is replaced
    pose 51+4      ─ proj ─┤  by a learned "missing" token (exactly - its input can't leak)
    colour 6       ─ proj ─┘
                       │  quality-aware gates: sigmoid(Linear(valid, quality, view, distance))
                       │  per branch; colour's gate is capped (supporting feature only)
                       ▼
           concat 4 x d_branch ── FiLM(view, distance) ── MLP ── Linear -> out_dim ── L2

Operator budget kept ONNX / RKNN friendly: Linear (Gemm), BatchNorm1d (folded at
export), ReLU, Sigmoid, Mul, Add, Slice, Concat, ReduceL2/Div. No attention/softmax.
"""
from __future__ import annotations

import hashlib
import json

import torch
from torch import nn
import torch.nn.functional as F

from . import features as FT

MODEL_FAMILY = "hybrid-fusion"


class FusionConfig(dict):
    DEFAULTS = {"out_dim": 256, "d_branch": 128, "hidden": 512, "dropout": 0.1,
                "colour_gate_max": 0.5, "input_dim": FT.INPUT_DIM, "layout": FT.LAYOUT_VERSION}

    def __init__(self, **kw):
        super().__init__({**self.DEFAULTS, **kw})

    def version(self, weights_digest=""):
        cfg = json.dumps(self, sort_keys=True)
        return f"{MODEL_FAMILY}-{hashlib.sha1((cfg + weights_digest).encode()).hexdigest()[:10]}"


def _proj(n_in, n_hidden, n_out, p):
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.BatchNorm1d(n_hidden), nn.ReLU(inplace=True),
                         nn.Dropout(p), nn.Linear(n_hidden, n_out))


class HybridFusionNet(nn.Module):
    def __init__(self, cfg: FusionConfig | None = None, num_classes: int = 0):
        super().__init__()
        self.cfg = cfg = cfg or FusionConfig()
        d, p = cfg["d_branch"], cfg["dropout"]
        L = FT.LAYOUT
        self._sl = {k: L[k] for k in L}
        self.proj = nn.ModuleDict({
            "appearance": _proj(FT.APP_DIM, 256, d, p),
            "shape": _proj(FT.SHAPE_DIM, 32, d, p),
            "pose": _proj(FT.KP_DIM + FT.POSE_RATIO_DIM, 64, d, p),
            "colour": _proj(FT.COLOUR_DIM, 16, d, p),
        })
        self.missing = nn.Parameter(torch.zeros(len(FT.BRANCHES), d))
        ctx = len(FT.BRANCHES) + len(FT.QUALITY_KEYS) + len(FT.VIEWS) + len(FT.DISTANCES)
        self.gate = nn.Linear(ctx, len(FT.BRANCHES))
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 2.0)          # start with gates ~open (0.88)
        cond = len(FT.VIEWS) + len(FT.DISTANCES)
        fused = d * len(FT.BRANCHES)
        self.film = nn.Linear(cond, 2 * fused)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)                  # start as identity
        self.mlp = nn.Sequential(nn.Linear(fused, cfg["hidden"]), nn.BatchNorm1d(cfg["hidden"]),
                                 nn.ReLU(inplace=True), nn.Dropout(p), nn.Linear(cfg["hidden"], cfg["out_dim"]))
        self.bnneck = nn.BatchNorm1d(cfg["out_dim"])
        self.classifier = nn.Linear(cfg["out_dim"], num_classes, bias=False) if num_classes > 0 else None

    def _part(self, x, name):
        a, b = self._sl[name]
        return x[:, a:b]

    def forward(self, x, return_logits=False):
        valid = self._part(x, "valid")
        inputs = {"appearance": self._part(x, "appearance"), "shape": self._part(x, "shape"),
                  "pose": torch.cat([self._part(x, "keypoints"), self._part(x, "pose_ratio")], 1),
                  "colour": self._part(x, "colour")}
        ctx = torch.cat([valid, self._part(x, "quality"), self._part(x, "view"), self._part(x, "distance")], 1)
        gates = torch.sigmoid(self.gate(ctx))
        outs = []
        for i, name in enumerate(FT.BRANCHES):
            v = valid[:, i:i + 1]
            h = self.proj[name](inputs[name] * v)                    # invalid input zeroed ...
            h = v * h + (1.0 - v) * self.missing[i:i + 1]            # ... and replaced by the token
            g = gates[:, i:i + 1]
            if name == "colour":
                g = g * self.cfg["colour_gate_max"]
            outs.append(h * g)
        f = torch.cat(outs, 1)
        gb = self.film(torch.cat([self._part(x, "view"), self._part(x, "distance")], 1))
        gamma, beta = gb.chunk(2, dim=1)
        f = f * (1.0 + gamma) + beta
        emb = self.mlp(f)
        emb_bn = self.bnneck(emb)
        out = F.normalize(emb_bn, dim=1)
        if return_logits and self.classifier is not None:
            return out, emb, self.classifier(emb_bn)
        return out


class ExportWrapper(nn.Module):
    """Inference graph only (no classifier): packed input -> L2-normalised embedding."""

    def __init__(self, net: HybridFusionNet):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)


def save_checkpoint(path, net: HybridFusionNet, extra=None):
    torch.save({"cfg": dict(net.cfg), "state": net.state_dict(),
                "num_classes": 0 if net.classifier is None else net.classifier.out_features,
                "extra": extra or {}}, path)


def load_checkpoint(path, for_inference=True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = FusionConfig(**ck["cfg"])
    if cfg["layout"] != FT.LAYOUT_VERSION:
        raise ValueError(f"checkpoint feature layout {cfg['layout']} != current {FT.LAYOUT_VERSION}")
    net = HybridFusionNet(cfg, num_classes=0 if for_inference else ck.get("num_classes", 0))
    state = {k: v for k, v in ck["state"].items() if not (for_inference and k.startswith("classifier."))}
    net.load_state_dict(state, strict=not for_inference)
    net.eval()
    return net, ck.get("extra", {})
