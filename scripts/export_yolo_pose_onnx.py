#!/usr/bin/env python3
"""Smart Security - Human Identification
Exports a YOLO11n-pose model to models/yolo11n-pose.onnx - the file
pose_estimator.py (Hybrid Re-ID "Branch C") looks for to turn on Pose Profile
Learning (Settings -> Tracking -> "Pose Profile Learning").

Without this file, pose_estimator.pose_available() is always False and
estimate_pose_from_box() always returns None (by design - never raises, never
fakes a signal), so Pose Profile Learning silently never saves anything even
with the toggle ON. (See the [PoseEstimator] console message app.py now prints
once when this is missing.)

RUN THIS ON A PC WITH INTERNET (your laptop/desktop is fine - it does NOT need
a GPU, and does NOT need to be the machine running the cameras/app.py). It
downloads the small (~6 MB) pretrained Ultralytics YOLO11n-pose weights the
first time it runs.

    python -m pip install ultralytics onnx onnxruntime --quiet
    python export_yolo_pose_onnx.py

Then copy the models/yolo11n-pose.onnx it creates into THIS project's models/
folder (next to yolo11n-seg.onnx and osnet_x0_25.onnx) and restart run.py.
Same idea as export_osnet_onnx.py and the export_yolo_model.bat step used for
yolo11n-seg.onnx - this is the pose-model equivalent of that step.

--------------------------------------------------------------------------------
Why the exported file must look exactly like this
--------------------------------------------------------------------------------
pose_estimator._decode_pose_output() expects the model's raw output0 tensor,
shape (1, 56, N) or (56, N): rows 0-3 = box (cx, cy, w, h), row 4 = box
confidence, rows 5.. = 17 keypoints x (x, y, confidence) = 5 + 17*3 = 56 rows.
That is exactly Ultralytics' own, un-postprocessed YOLO-pose ONNX export (no
NMS baked into the graph - this script decodes the single best detection in
the crop itself, since pose_estimator.py runs the model TOP-DOWN on an already
-detected person box, not as its own whole-frame detector). Do not pass
`nms=True` or `simplify` options that change this output shape.
"""
import argparse
import sys
from pathlib import Path

# Must match pose_estimator.DEFAULT_INPUT_HW (height, width) if the exported
# model has a dynamic input size; a static-input export is used as-is either way.
INPUT_HW = (256, 256)

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
DEST_PATH = MODELS_DIR / "yolo11n-pose.onnx"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="yolo11n-pose.pt",
                         help="Ultralytics weights to export - defaults to the standard pretrained "
                              "yolo11n-pose.pt (auto-downloaded). Pass a path to your own fine-tuned "
                              ".pt file here if you have one.")
    parser.add_argument("--imgsz", type=int, default=INPUT_HW[0],
                         help=f"Square input size for the exported model (default {INPUT_HW[0]}, "
                              f"matching pose_estimator.py's fallback input size).")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics is not installed. Run:\n    python -m pip install ultralytics onnx onnxruntime")
        sys.exit(1)

    print(f"Loading {args.weights} (downloads automatically the first time if it's a standard name)...")
    model = YOLO(args.weights)

    print(f"Exporting to ONNX at {args.imgsz}x{args.imgsz}, no NMS baked in (pose_estimator.py decodes it itself)...")
    exported_path = model.export(format="onnx", imgsz=args.imgsz, nms=False, simplify=True)
    exported_path = Path(exported_path)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    exported_path.replace(DEST_PATH)
    print(f"\nDone: {DEST_PATH}")
    print("Copy this models/ folder's yolo11n-pose.onnx into the project on the machine running run.py "
          "(next to yolo11n-seg.onnx and osnet_x0_25.onnx), then restart run.py.")
    print("On startup / first use you should see: \"[PoseEstimator] Pose model loaded: yolo11n-pose.onnx\"")


if __name__ == "__main__":
    main()
