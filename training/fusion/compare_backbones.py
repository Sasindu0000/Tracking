"""Compare OSNet backbones (ONNX files) on labelled body crops from YOUR cameras.

    python -m fusion.compare_backbones --data DIR model1.onnx model2.onnx ...

DIR layout:  DIR/<person>/<group>/*.jpg
    <group> = one recording session / view / outfit (e.g. purple_front, purple_back,
    blue_live). Two crops of the same person count as a GENUINE pair only when they
    come from DIFFERENT groups - adjacent frames of one walk are near-copies and would
    make every model look perfect. Different persons = IMPOSTOR pairs.
    Group names containing "outfit2"/"blue"/... are reported via --change-pairs as the
    clothing-change subset: "person:groupA,groupB" (e.g. S:blue_live,purple_front).

Every crop goes through cross_cam_reid's own preprocessing (same as the live app);
only the ONNX file changes. Reported per model:
    AUC              genuine-vs-impostor separation (1.0 = perfect, 0.5 = chance)
    gen / imp mean   mean cosine of genuine / impostor pairs
    TAR@FMR0         share of genuine pairs scoring above the HIGHEST impostor pair
    rank1            each crop's best match among other-group crops is the same person
    change gen/imp   clothing-change genuine pairs vs impostor pairs (mean cosine)
Small hand-labelled sets are indicative only - re-run on reid_samples sessions later.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # training/ (the fusion package)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # project root (smart_security)
import cv2  # noqa: E402
from smart_security.reid import cross_cam_reid  # noqa: E402


def _use_model(path):
    cross_cam_reid.MODEL_PATH = Path(path)
    cross_cam_reid._onnx_session = None
    cross_cam_reid._onnx_tried = False


def _embed(img):
    h, w = img.shape[:2]
    e = cross_cam_reid.extract_embedding_from_box(img, {"x1": 0, "y1": 0, "x2": w - 1, "y2": h - 1})
    if e is None:
        return None
    e = np.asarray(e, dtype=np.float32)
    return e / max(1e-12, float(np.linalg.norm(e)))


def load(data_dir):
    items = []
    for f in sorted(glob.glob(os.path.join(data_dir, "*", "*", "*.jpg"))):
        group = Path(f).parent.name
        person = Path(f).parent.parent.name
        img = cv2.imread(f)
        if img is not None:
            items.append((person, group, img))
    return items


def _auc(gen, imp):
    if not gen or not imp:
        return None
    g, i = np.asarray(gen), np.asarray(imp)
    return float((g[:, None] > i[None, :]).mean() + 0.5 * (g[:, None] == i[None, :]).mean())


def evaluate(items, model, change_pairs=()):
    _use_model(model)
    embs = [_embed(img) for _, _, img in items]
    keep = [k for k, e in enumerate(embs) if e is not None]
    gen, imp, change_gen = [], [], []
    change = {(p, frozenset(gs)) for p, gs in change_pairs}
    for a, b in itertools.combinations(keep, 2):
        (pa, ga, _), (pb, gb, _) = items[a], items[b]
        s = float(np.dot(embs[a], embs[b]))
        if pa != pb:
            imp.append(s)
        elif ga != gb:
            gen.append(s)
            if (pa, frozenset((ga, gb))) in change:
                change_gen.append(s)
    r1 = n = 0
    for a in keep:
        pa, ga, _ = items[a]
        cands = [(float(np.dot(embs[a], embs[b])), items[b][0]) for b in keep
                 if b != a and items[b][1] != ga and not (items[b][0] == pa and items[b][1] == ga)]
        if not any(p == pa for _, p in cands):
            continue
        n += 1
        r1 += max(cands)[1] == pa
    top_imp = max(imp) if imp else None
    return {"crops": len(keep), "gen_pairs": len(gen), "imp_pairs": len(imp),
            "AUC": _auc(gen, imp), "gen_mean": float(np.mean(gen)) if gen else None,
            "imp_mean": float(np.mean(imp)) if imp else None,
            "TAR@FMR0": float(np.mean(np.asarray(gen) > top_imp)) if gen and top_imp is not None else None,
            "rank1": r1 / n if n else None, "rank1_n": n,
            "change_gen_mean": float(np.mean(change_gen)) if change_gen else None,
            "change_AUC": _auc(change_gen, imp)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--change-pairs", nargs="*", default=[],
                    help='clothing-change group pairs, e.g. "S:blue_live,purple_front"')
    ap.add_argument("models", nargs="+")
    a = ap.parse_args(argv)
    items = load(a.data)
    people = sorted({p for p, _, _ in items})
    print(f"{len(items)} crops, {len(people)} people: "
          + ", ".join(f"{p}({sum(1 for q, _, _ in items if q == p)})" for p in people))
    cps = []
    for s in a.change_pairs:
        p, gs = s.split(":", 1)
        cps.append((p, gs.split(",")))
    f = lambda v: "  -- " if v is None else f"{v:5.3f}"
    print(f"{'model':40s} {'AUC':>5s} {'gen':>5s} {'imp':>5s} {'TAR@FMR0':>8s} {'rank1':>5s} "
          f"{'chgGen':>6s} {'chgAUC':>6s}")
    for m in a.models:
        r = evaluate(items, m, cps)
        print(f"{Path(m).name:40s} {f(r['AUC'])} {f(r['gen_mean'])} {f(r['imp_mean'])} {f(r['TAR@FMR0']):>8s} "
              f"{f(r['rank1'])} {f(r['change_gen_mean']):>6s} {f(r['change_AUC']):>6s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
