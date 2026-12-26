"""Compile a `.cu` file with nvcc and launch its kernels through the driver.

A launch goes to PyTorch's current stream, so it also works while a CUDA graph is recorded.
"""

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import sysconfig
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).parent
# The compiler that PyTorch's packages bring along, whose version `uv.lock` fixes, before one of the system.
_CUDA_FOLDERS = (Path(sysconfig.get_path("purelib")) / "nvidia/cu13", os.environ.get("CUDA_HOME"), "/usr/local/cuda")
_COMPILERS = [Path(folder) / "bin/nvcc" for folder in _CUDA_FOLDERS if folder]
NVCC = next((path for path in _COMPILERS if path.exists()), _COMPILERS[-1])
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "lowrank_qwen_cuda"
FLAGS = ("-O3", "-std=c++20", "-arch=sm_90a")


def check_machine() -> None:
    """Raise a RuntimeError if the kernels cannot be compiled or run here."""
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError(f"the CUDA kernels are built for H100 and H200 GPUs, not for {torch.cuda.get_device_name()}")
    if not NVCC.exists():
        raise RuntimeError(f"the CUDA kernels need the compiler nvcc, which is not at {NVCC}")
    if shutil.which("gcc") is None:
        raise RuntimeError("nvcc, which compiles the CUDA kernels, needs gcc")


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


@functools.cache
def _launcher():
    launcher = _driver().cuLaunchKernel
    pointers = ctypes.POINTER(ctypes.c_void_p)
    launcher.argtypes = [ctypes.c_void_p, *[ctypes.c_uint] * 7, ctypes.c_void_p, pointers, ctypes.c_void_p]
    return launcher


@functools.cache
def _stream(stream_id: int, device: int, device_type: int) -> int:
    return torch.cuda.Stream(stream_id=stream_id, device_index=device, device_type=device_type).cuda_stream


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
    pointers = (ctypes.c_void_p * len(values))(*map(ctypes.addressof, values))
    # The same as `torch.cuda.current_stream().cuda_stream`, which takes a quarter of the time of a launch.
    stream = _stream(*torch._C._cuda_getCurrentStream(torch._C._cuda_getDevice()))
    _check(_launcher()(kernel, *groups, *threads, scratch_bytes, stream, pointers, None))
