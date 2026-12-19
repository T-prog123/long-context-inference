"""Compile for the RTX 5090 using the active environment's nvcc."""
import ctypes
import functools
from pathlib import Path
import subprocess
import sysconfig
import tempfile

HERE = Path(__file__).resolve().parent
JIT = HERE.parents[3] / "sglang/python/sglang/kernels/jit"


@functools.cache
def library(source):
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "kernel.so"
        subprocess.run([
            "nvcc", "-std=c++20", "-arch=sm_120f", "-O3", "-DSGL_CUDA_ARCH=1200", "--expt-relaxed-constexpr",
            "-shared", "-Xcompiler=-fPIC", f"-I{JIT}/include", f"-I{JIT}/csrc",
            f"-I{sysconfig.get_path('purelib')}/tvm_ffi/include",
            str(source), "-o", str(out)
        ], check=True)
        return ctypes.CDLL(str(out))
