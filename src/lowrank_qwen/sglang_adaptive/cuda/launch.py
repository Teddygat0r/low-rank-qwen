"""Compile a `.cu` file with nvcc and launch its kernels through the driver.

A launch goes to PyTorch's current stream, so it also works while a CUDA graph is recorded.
"""

import ctypes
import functools
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).parent
NVCC = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc"
CACHE = Path(os.environ.get("XDG_CACHE_HOME", tempfile.gettempdir())) / "lowrank_qwen_cuda"
FLAGS = ("-O3", "-std=c++20", "-arch=sm_90a")


def compiled(source: str, defines: tuple[str, ...] = ()) -> bytes:
    """The cubin of `source`, a file next to this one, kept by the hash of all sources here and the options."""
    texts = [path.read_bytes() for path in sorted([*HERE.glob("*.cu"), *HERE.glob("*.h")])]
    options = [*FLAGS, *(f"-D{define}" for define in defines)]
    key = hashlib.sha256(b"\0".join([source.encode(), str(NVCC).encode(), *map(str.encode, options), *texts]))
    path = CACHE / f"{key.hexdigest()}.cubin"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            built = Path(folder) / "out.cubin"
            subprocess.run([NVCC, *options, "--cubin", "-o", built, HERE / source], check=True)
            built.replace(path)  # another process may be building the same
    return path.read_bytes()


@functools.cache
def _driver():
    return ctypes.CDLL("libcuda.so.1")


def _check(error: int) -> None:
    if error:
        text = ctypes.c_char_p()
        _driver().cuGetErrorString(error, ctypes.byref(text))
        raise RuntimeError(f"CUDA driver error {error}: {(text.value or b'unknown').decode()}")


@functools.cache
def function(source: str, name: str, defines: tuple[str, ...] = ()) -> ctypes.c_void_p:
    """The `extern "C"` kernel `name` of `source`."""
    torch.cuda.init()
    module, found = ctypes.c_void_p(), ctypes.c_void_p()
    _check(_driver().cuModuleLoadData(ctypes.byref(module), compiled(source, defines)))
    _check(_driver().cuModuleGetFunction(ctypes.byref(found), module, name.encode()))
    return found


def _argument(x):
    if isinstance(x, torch.Tensor):
        return ctypes.c_void_p(x.data_ptr())
    if isinstance(x, float):
        return ctypes.c_float(x)
    if isinstance(x, int):
        return ctypes.c_int32(x)
    return x  # already a ctypes value


def launch(kernel: ctypes.c_void_p, groups, threads, *arguments, scratch_bytes: int = 0) -> None:
    """Run `kernel` on a grid of `groups` (x, y, z) of `threads` (x, y, z) each."""
    values = [_argument(x) for x in arguments]
    pointers = (ctypes.c_void_p * len(values))(*(ctypes.addressof(value) for value in values))
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    sizes = [ctypes.c_uint(x) for x in (*groups, *threads, scratch_bytes)]
    _check(_driver().cuLaunchKernel(kernel, *sizes, stream, pointers, None))
