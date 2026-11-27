@echo off
setlocal
cd /d "%~dp0.."

if not exist "models" mkdir "models"

set "URL=https://raw.githubusercontent.com/facenox/face-antispoof-onnx/main/models/best_model_quantized.onnx"
set "TEMPFILE=models\best_model_quantized.onnx.download"
set "TARGET=models\best_model_quantized.onnx"

echo Downloading Facenox best_model_quantized.onnx...
curl.exe -L --fail --retry 2 --output "%TEMPFILE%" "%URL%"
if errorlevel 1 (
    echo.
    echo ERROR: Download failed. Check internet connection and try again.
    if exist "%TEMPFILE%" del "%TEMPFILE%"
    pause
    exit /b 1
)

for %%F in ("%TEMPFILE%") do if %%~zF LSS 100000 (
    echo ERROR: Downloaded file is unexpectedly small. The model was not installed.
    del "%TEMPFILE%"
    pause
    exit /b 1
)

if exist "%TARGET%" (
    echo Existing Facenox model found; saving backup as best_model_quantized.onnx.bak
    copy /y "%TARGET%" "models\best_model_quantized.onnx.bak" >nul
)

move /y "%TEMPFILE%" "%TARGET%" >nul
if errorlevel 1 (
    echo ERROR: Could not move model into models folder.
    pause
    exit /b 1
)

if exist "models\minifasnet_v2.onnx" (
    echo Moving old MiniFASNet 3-class model aside so it is no longer used...
    if exist "models\minifasnet_v2.onnx.bak" del "models\minifasnet_v2.onnx.bak"
    move "models\minifasnet_v2.onnx" "models\minifasnet_v2.onnx.bak" >nul
)

echo.
echo SUCCESS: Installed models\best_model_quantized.onnx
echo The updated face_detection.py uses only this two-class model.
echo Restart the app with: python run.py
pause
