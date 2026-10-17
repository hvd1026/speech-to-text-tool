import ctypes
import gc
import sys
from typing import Optional


def trim_os_memory() -> None:
    """Force operating system to trim process working set and reclaim RAM."""
    if sys.platform == "win32":
        try:
            psapi = ctypes.WinDLL("psapi")
            kernel32 = ctypes.WinDLL("kernel32")

            EmptyWorkingSet = psapi.EmptyWorkingSet
            EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            EmptyWorkingSet.restype = ctypes.c_int

            GetCurrentProcess = kernel32.GetCurrentProcess
            GetCurrentProcess.restype = ctypes.c_void_p

            EmptyWorkingSet(GetCurrentProcess())
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception:
            pass


def free_all_resources() -> None:
    """
    Completely release model weights, recognizers, VAD sessions,
    run garbage collection, and return all freed memory pages back to OS.
    """
    # 1. Clear cached Sherpa-ONNX recognizers
    try:
        from . import model_manager
        model_manager._RECOGNIZERS.clear()
    except Exception:
        pass

    # 2. Clear Silero VAD detector
    try:
        from . import vad_chunker
        vad_chunker._VAD_DETECTOR = None
    except Exception:
        pass

    # 3. Multiple GC passes to break cyclical references
    for _ in range(3):
        gc.collect()

    # 4. Return freed pages to OS
    trim_os_memory()
