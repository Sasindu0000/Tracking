"""Smart Security - GPU (CUDA) settings that lower CPU use without changing results.

1. Blocking sync (CUDA_BLOCKING_SYNC=1, default ON)
   By default a CUDA program whose GPU work is running keeps one CPU thread
   busy-waiting ("spinning") until the GPU finishes. With face detection,
   recognition, age/gender and YOLO all on the GPU, that spinning shows up as
   high CPU % exactly when faces are in view. Blocking sync makes the waiting
   thread sleep instead. The models, inputs and outputs are identical; only
   the waiting changes (it can add a fraction of a millisecond per call).
   It must be set before the first CUDA session is created, so
   enable_cuda_blocking_sync() is called by face_detection.py and
   person_detection.py right before they create their sessions.

2. CUDA provider options (cuda_provider())
   arena_extend_strategy=kSameAsRequested grows GPU memory only as needed
   (a 2 GB card like the GTX 960 is otherwise easily filled), and
   cudnn_conv_algo_search=HEURISTIC avoids the large temporary workspace of
   the exhaustive search. Set CUDNN_ALGO_SEARCH=EXHAUSTIVE to restore it.
"""
from __future__ import annotations

import ctypes
import os

CU_CTX_SCHED_BLOCKING_SYNC = 0x04
_cuda_dll_dirs = []


def register_cuda_dll_dirs():
    """Make the pip-installed CUDA 11.8 / cuDNN 8 DLLs (nvidia-*-cu11 wheels,
    installed under site-packages/nvidia/<lib>/bin) findable by onnxruntime-gpu's
    CUDA provider on Windows. Must run before the first CUDA session is created.
    Only the cu11 libraries are added: the GTX 960's driver (522.x) supports
    CUDA <= 11.8, and onnxruntime-gpu 1.16.3 is the CUDA 11.8 build."""
    if os.name != "nt" or _cuda_dll_dirs:
        return _cuda_dll_dirs
    try:
        import importlib.util
        spec = importlib.util.find_spec("nvidia")
        roots = list(spec.submodule_search_locations or []) if spec else []
    except Exception:
        roots = []
    wanted = ("cuda_runtime", "cublas", "cufft", "curand", "cudnn")
    for root in roots:
        for lib in wanted:
            bin_dir = os.path.join(root, lib, "bin")
            if not os.path.isdir(bin_dir):
                continue
            # cu11 and cu12 wheels share these folders; only use one holding cu11 DLLs.
            names = os.listdir(bin_dir)
            if not any(("64_11" in n or "64_8" in n or "64_10" in n) for n in names):
                continue
            try:
                os.add_dll_directory(bin_dir)
            except (OSError, AttributeError):
                pass
            _cuda_dll_dirs.append(bin_dir)
    if _cuda_dll_dirs:
        # onnxruntime loads onnxruntime_providers_cuda.dll with the default DLL
        # search, which uses PATH for its dependencies - add_dll_directory alone
        # is not always enough.
        os.environ["PATH"] = os.pathsep.join(_cuda_dll_dirs + [os.environ.get("PATH", "")])
    return _cuda_dll_dirs


register_cuda_dll_dirs()


# --- automatic CPU fallback after a GPU crash --------------------------------
# A Windows driver reset (TDR, "device removed" 887A0005), an out-of-memory on
# the small 2 GB card, etc. leaves the process's CUDA context permanently dead:
# every later inference fails with "CUDA failure 999". Instead of failing every
# frame until someone restarts the app, the first such error flips this switch,
# each model drops its CUDA session, and reloads on the CPU on its next call.
_cuda_broken = False
_CUDA_ERROR_MARKERS = ("CUDA failure", "CUDNN failure", "CUBLAS failure", "cudaError",
                       "CUDA error", "out of memory")


def cuda_usable():
    """False once a CUDA failure has been seen in this process (or FORCE_CPU=1)."""
    return not _cuda_broken and os.environ.get("FORCE_CPU", "0") != "1"


def filter_providers(available):
    """onnxruntime's available-provider list, minus CUDA/TensorRT when the GPU is unusable."""
    if cuda_usable():
        return list(available)
    return [p for p in available if p not in ("CUDAExecutionProvider", "TensorrtExecutionProvider")]


def report_failure(exc, who=""):
    """Call from an inference error handler. True when exc is a GPU failure -
    the caller should then drop its session so it reloads on the CPU."""
    global _cuda_broken
    text = str(exc)
    if not any(m in text for m in _CUDA_ERROR_MARKERS):
        return False
    if not _cuda_broken:
        _cuda_broken = True
        print(f"[GPU] GPU failure in {who or 'a model'} - switching ALL models to CPU for the rest "
              f"of this run (restart the app to use the GPU again). Error: {text[:160]}")
    return True
_blocking_state = None   # None = not tried, True/False = result
_blocking_message = ""


def enable_cuda_blocking_sync():
    """Ask the NVIDIA driver to let the CPU sleep while waiting for the GPU."""
    global _blocking_state, _blocking_message
    if _blocking_state is not None:
        return _blocking_state
    _blocking_state = False
    if os.environ.get("CUDA_BLOCKING_SYNC", "1") != "1":
        _blocking_message = "off (CUDA_BLOCKING_SYNC=0)"
        return False
    try:
        lib = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    except OSError:
        _blocking_message = "NVIDIA driver library not found"
        return False
    try:
        if lib.cuInit(0) != 0:
            _blocking_message = "cuInit failed"
            return False
        device = ctypes.c_int()
        if lib.cuDeviceGet(ctypes.byref(device), 0) != 0:
            _blocking_message = "no CUDA device 0"
            return False
        set_flags = getattr(lib, "cuDevicePrimaryCtxSetFlags_v2", None) or getattr(lib, "cuDevicePrimaryCtxSetFlags", None)
        if set_flags is None:
            _blocking_message = "driver too old"
            return False
        result = set_flags(device, ctypes.c_uint(CU_CTX_SCHED_BLOCKING_SYNC))
        _blocking_state = result == 0
        _blocking_message = "on" if _blocking_state else f"not applied (CUDA error {result})"
    except Exception as exc:  # never stop the app because of this optimisation
        _blocking_message = f"not applied ({exc})"
        _blocking_state = False
    print(f"[GPU] CUDA blocking sync: {_blocking_message}")
    return _blocking_state


def cuda_provider():
    """('CUDAExecutionProvider', options) tuple for onnxruntime."""
    algo = os.environ.get("CUDNN_ALGO_SEARCH", "HEURISTIC").upper()
    if algo not in ("EXHAUSTIVE", "HEURISTIC", "DEFAULT"):
        algo = "HEURISTIC"
    return ("CUDAExecutionProvider", {
        "device_id": 0,
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_algo_search": algo,
        "do_copy_in_default_stream": True,
    })


def with_cuda_options(providers):
    """Replace a plain 'CUDAExecutionProvider' entry with the tuned tuple."""
    out = []
    for provider in providers or []:
        name = provider[0] if isinstance(provider, (tuple, list)) else provider
        out.append(cuda_provider() if name == "CUDAExecutionProvider" else provider)
    return out


def get_info():
    return {"cuda_blocking_sync": _blocking_message or "not used",
            "cudnn_conv_algo_search": cuda_provider()[1]["cudnn_conv_algo_search"]}
