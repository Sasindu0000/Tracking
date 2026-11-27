@echo off
REM ============================================================
REM  Smart Security - create models\yolo11n-seg.onnx (run once)
REM
REM  Ultralytics + PyTorch are installed in a SEPARATE folder
REM  (yolo_export_env) so they cannot change the versions used
REM  by the main app (onnxruntime, insightface, opencv).
REM  The app itself only needs the .onnx file + onnxruntime.
REM  After it finishes you can delete yolo_export_env.
REM ============================================================
cd /d "%~dp0.."

if exist "models\yolo11n-seg.onnx" (
    echo models\yolo11n-seg.onnx already exists. Nothing to do.
    pause
    exit /b 0
)

echo [1/4] Creating export environment (yolo_export_env)...
python -m venv yolo_export_env || goto :error

echo [2/4] Installing ultralytics (downloads PyTorch, may take a few minutes)...
yolo_export_env\Scripts\python -m pip install --upgrade pip
yolo_export_env\Scripts\python -m pip install ultralytics onnx onnxslim || goto :error

echo [3/4] Downloading yolo11n-seg.pt and exporting to ONNX...
yolo_export_env\Scripts\python -c "from ultralytics import YOLO; YOLO('yolo11n-seg.pt').export(format='onnx', imgsz=640, opset=12, dynamic=False, simplify=True)" || goto :error

echo [4/4] Moving the model to models\ ...
if not exist models mkdir models
move /Y yolo11n-seg.onnx models\yolo11n-seg.onnx || goto :error
if exist yolo11n-seg.pt del /Q yolo11n-seg.pt

echo.
echo Done: models\yolo11n-seg.onnx
echo Restart the app, then turn ON "Person Detection" in System Settings - Detection.
echo You can now delete the yolo_export_env folder to free disk space.
pause
exit /b 0

:error
echo.
echo Export failed. Check your internet connection and that Python 3.9-3.12 is installed.
pause
exit /b 1
