#!/usr/bin/env python3
"""Smart Security - Human Identification
Exports an OSNet (osnet_x0_25) person re-identification backbone to
models/osnet_x0_25.onnx - the file cross_cam_reid.py looks for to turn on real
OSNet-based appearance matching.

Without this file, cross_cam_reid.extract_embedding() / extract_embedding_from_box()
always return None (by design - this project does NOT fall back to a colour
histogram), so every appearance-based feature stays silently off and matching is by
face only:
    - Settings -> Tracking -> "Cross-Camera Tracking (OSNet)"
    - Settings -> Tracking -> "Track People Without Faces (OSNet)"
    - Settings -> Tracking -> "Recognize Authorized Persons by Body/Clothing"
The startup log says which state you're in: "OSNet model loaded: osnet_x0_25.onnx"
once this file exists, or "No OSNet model file yet (models/osnet_x0_25.onnx) - run
export_osnet_onnx.py" until it does.

RUN THIS ON A PC WITH INTERNET (your laptop/desktop is fine - it does NOT need a
GPU, and does NOT need to be the machine running the cameras/app.py). It downloads
a small (~2 MB) pretrained OSNet backbone the first time it runs.

    python -m pip install torch torchvision torchreid onnxruntime --quiet
    python export_osnet_onnx.py

Then copy the models/osnet_x0_25.onnx it creates into THIS project's models/ folder
(next to yolo11n-seg.onnx, if you have person detection set up) and restart run.py.

--------------------------------------------------------------------------------
Why torchreid, and what weights this actually exports
--------------------------------------------------------------------------------
torchreid (https://github.com/KaiyangZhou/deep-person-reid) is the reference
implementation of OSNet, written by the same authors as the OSNet paper, and it
manages its own pretrained-weight download internally. That means this script never
has to hardcode a Google Drive / file-hosting link of its own that could go stale -
it simply asks torchreid to build the model with pretrained=True and lets torchreid
fetch whatever it currently fetches.

What that download actually is: an ImageNet-pretrained OSNet backbone (general
visual features), not a checkpoint fine-tuned specifically on a person
re-identification dataset (e.g. Market-1501). A re-id-finetuned checkpoint gives
noticeably better "is this the same person's clothing" accuracy, but the official
ones are larger, separately licensed downloads with their own hosting that changes
over time, so this script does not try to fetch one automatically. In practice the
ImageNet-pretrained backbone is already a large step up for this project over having
nothing at all - it is real, learned, 512-dimensional visual features instead of a
plain colour histogram, which is exactly what "OSNet" means everywhere else in this
codebase (cross_cam_reid.py, Settings -> Tracking).

If you later obtain a re-id-finetuned osnet_x0_25 checkpoint (a .pth file - for
example one of the ones listed in torchreid's own MODEL_ZOO.md on GitHub), pass its
path with --weights and this script will load it before exporting, giving you the
better-accuracy version with no other changes needed:

    python export_osnet_onnx.py --weights /path/to/osnet_x0_25_market1501.pth
"""
import argparse
import sys
from pathlib import Path

# Must match cross_cam_reid.OSNET_INPUT_HW (height, width) - the standard OSNet/
# person-reid input size. Changing this here without changing it there (or vice
# versa) would silently feed the model the wrong-shaped crop.
OSNET_INPUT_HW = (256, 128)


def main():
    parser = argparse.ArgumentParser(
        description="Export an OSNet (osnet_x0_25) backbone to models/osnet_x0_25.onnx "
                    "for this project's OSNet-based appearance matching.")
    parser.add_argument("--weights", default=None,
                         help="Optional path to a re-id-finetuned osnet_x0_25 .pth checkpoint "
                              "to load instead of the plain ImageNet backbone.")
    parser.add_argument("--out", default=None,
                         help="Output .onnx path (default: models/osnet_x0_25.onnx next to this script).")
    args = parser.parse_args()

    try:
        import torch
    except ImportError:
        sys.exit("PyTorch is not installed. Run:\n    python -m pip install torch torchvision --quiet")
    try:
        import torchreid
    except ImportError:
        sys.exit(
            "torchreid is not installed. Run:\n    python -m pip install torchreid --quiet\n"
            "(torchreid is the reference OSNet implementation; it manages its own\n"
            "pretrained-weight download, so this script never hardcodes a download link.)")

    print("Building osnet_x0_25 (this downloads the pretrained backbone the first time "
          "this runs on this machine)...")
    model = torchreid.models.build_model(name="osnet_x0_25", num_classes=1000, pretrained=True)
    model.eval()

    if args.weights:
        print(f"Loading fine-tuned weights from {args.weights} ...")
        torchreid.utils.load_pretrained_weights(model, args.weights)

    class FeatureOnly(torch.nn.Module):
        """Wraps the torchreid model so the exported ONNX graph always outputs just
        the pre-classifier global feature vector (what cross_cam_reid.py expects),
        regardless of whether this torchreid version's eval-mode forward() returns
        a bare tensor or a (features, logits)-style tuple."""
        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, x):
            out = self.base(x)
            if isinstance(out, (tuple, list)):
                out = out[0]
            return out

    wrapped = FeatureOnly(model)
    wrapped.eval()

    dummy = torch.randn(1, 3, OSNET_INPUT_HW[0], OSNET_INPUT_HW[1])
    with torch.no_grad():
        sample_out = wrapped(dummy)
    print(f"Feature vector size: {sample_out.shape[-1]} "
          "(cross_cam_reid.py normalizes and compares whatever size this is)")

    out_path = Path(args.out) if args.out else Path(__file__).resolve().parents[1] / "models" / "osnet_x0_25.onnx"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    export_kwargs = dict(
        input_names=["input"], output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=12,
    )
    try:
        # Recent torch (2.x) added a newer "dynamo" ONNX exporter that is used by
        # default and needs the separate onnxscript package. The older,
        # dependency-free TorchScript-based exporter (dynamo=False) is all this
        # small model needs, so prefer it and avoid requiring onnxscript at all.
        torch.onnx.export(wrapped, dummy, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        # Older torch versions do not have the dynamo= argument at all - just the
        # one exporter, so export normally.
        torch.onnx.export(wrapped, dummy, str(out_path), **export_kwargs)
    print(f"Wrote {out_path}")

    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        result = session.run(None, {"input": dummy.numpy()})
        print(f"Verified: onnxruntime can load and run it (output shape {result[0].shape}).")
    except ImportError:
        print("(Install onnxruntime to self-test the export here: pip install onnxruntime - "
              "not required, app.py's own onnxruntime will load it either way.)")
    except Exception as exc:
        print(f"WARNING: the exported file did not run cleanly in onnxruntime: {exc}\n"
              "Do not copy this file into the project until this is resolved.")
        sys.exit(1)

    print(f"\nDone. Copy {out_path.name} into this project's models/ folder "
          "(next to yolo11n-seg.onnx, if you have one) and restart run.py.\n"
          "The startup log should then say '[CrossCamReID] OSNet model loaded: "
          "osnet_x0_25.onnx' instead of 'No OSNet model file yet'.")


if __name__ == "__main__":
    main()
