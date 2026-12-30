"""Shared Sherpa-ONNX runtime loader for Android/Termux."""

import ctypes
import os
import sys
from pathlib import Path


def load_sherpa():
    """Load Android native libraries before importing sherpa-onnx."""

    package_dir = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "sherpa_onnx"
    )

    library_dir = package_dir / "lib"

    onnx_library = library_dir / "libonnxruntime.so"

    prefix = os.environ.get("PREFIX")
    if not prefix:
        raise RuntimeError("PREFIX environment variable is not set")

    cxx_library = Path(prefix) / "lib" / "libc++_shared.so"

    if not onnx_library.is_file():
        raise FileNotFoundError(
            f"ONNX Runtime library not found: {onnx_library}"
        )

    if not cxx_library.is_file():
        raise FileNotFoundError(
            f"Android C++ runtime not found: {cxx_library}"
        )

    ctypes.CDLL(str(onnx_library), mode=ctypes.RTLD_GLOBAL)
    ctypes.CDLL(str(cxx_library), mode=ctypes.RTLD_GLOBAL)

    import sherpa_onnx

    return sherpa_onnx
