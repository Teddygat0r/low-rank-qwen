"""Published decode kernels of Gated DeltaNet behind one small interface, for `kernel_race.py`.

Kernels that come with SGLang, FlashInfer and vLLM are taken from the environment this runs in; the others from
$KERNELS, the folder that `scripts/fetch_kernels.sh` fills. Every kernel gets the same packed inputs. What a kernel
leaves to its caller (separate q, k and v, or normalised ones) is prepared by `Inputs` and not timed; `prepared` says so.
"""

import ctypes
import functools
import hashlib
import importlib
import importlib.util
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import torch

LAYERS, KEY_HEADS, HEADS, DIM = 24, 16, 32, 128
SCALE = DIM**-0.5
WINDOW = 16  # tokens that a kernel with a buffer collects before it writes the state; the default of all of them
DOWNLOADS = Path(os.environ.get("KERNELS", "."))
fp32, bf16 = torch.float32, torch.bfloat16
NAMES = {fp32: "fp32", bf16: "bf16"}


class Inputs:
    """What the model hands to the kernel for one token of `batch` requests. `draw` replaces the values in place.

    With `directions`, all keys of a head lie in that many random directions, so its state has that rank at most.
    """

    def __init__(self, batch: int, directions: int | None = None):
        cuda = {"device": "cuda"}
        self.batch = batch
        self.slots = torch.randperm(batch, dtype=torch.int32, **cuda) + 1
        # The kernels written for 8 heads get the batch as 4 times as many requests, which must share these.
        self.A_log = (torch.randn(8, **cuda) - 3).repeat(HEADS // 8)
        self.dt_bias = torch.randn(8, **cuda).repeat(HEADS // 8)
        self.dt_bias_keys = torch.randn(HEADS, DIM, **cuda)
        self.mixed = torch.zeros(batch, (2 * KEY_HEADS + HEADS) * DIM, dtype=bf16, **cuda)
        self.a, self.b = torch.zeros(2, batch, HEADS, dtype=bf16, **cuda).unbind()
        self.a_keys = torch.zeros(batch, HEADS, DIM, dtype=bf16, **cuda)
        self.out = torch.zeros(batch, 1, HEADS, DIM, dtype=bf16, **cuda)
        q, k, v = self.mixed.split([KEY_HEADS * DIM, KEY_HEADS * DIM, HEADS * DIM], dim=1)
        self.q, self.k = (x.view(batch, 1, KEY_HEADS, DIM) for x in (q, k))
        self.v = v.view(batch, 1, HEADS, DIM)
        self.contiguous = [torch.zeros_like(x) for x in (self.q, self.k, self.v)]
        self.normalised = [torch.zeros_like(x) for x in (self.q, self.k)]
        self.basis = None if directions is None else torch.randn(batch, KEY_HEADS, directions, DIM, **cuda)
        self.draw()

    def draw(self):
        for x in (self.mixed, self.a, self.b, self.a_keys):
            x.copy_(torch.randn(x.shape, device="cuda"))
        if self.basis is not None:
            weights = torch.randn(self.batch, KEY_HEADS, 1, self.basis.shape[2], device="cuda")
            self.k.copy_((weights @ self.basis).view_as(self.k))
        for copy, x in zip(self.contiguous, (self.q, self.k, self.v), strict=True):
            copy.copy_(x)
        for copy, x in zip(self.normalised, (self.q, self.k), strict=True):
            copy.copy_(x.float() * (x.float().square().sum(-1, keepdim=True) + 1e-6).rsqrt())


class Reference:
    """The same recurrence in float64, from states of zero."""

    def __init__(self, inputs: Inputs, per_key: bool):
        self.state = torch.zeros(inputs.batch, HEADS, DIM, DIM, dtype=torch.float64, device="cuda")
        self.per_key = per_key

    def step(self, x: Inputs) -> torch.Tensor:
        q, k = (
            (y * (y.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).repeat_interleave(HEADS // KEY_HEADS, 1)
            for y in (x.q[:, 0].double(), x.k[:, 0].double())
        )
        gate = x.a_keys.double() + x.dt_bias_keys if self.per_key else (x.a.double() + x.dt_bias)[..., None]
        decay = (-x.A_log.double().exp()[:, None] * torch.nn.functional.softplus(gate)).exp()
        self.state *= decay[:, :, None]
        error = x.v[:, 0].double() - torch.einsum("bhvk,bhk->bhv", self.state, k)
        self.state += (x.b.double().sigmoid()[..., None] * error)[..., None] * k[:, :, None]
        return torch.einsum("bhvk,bhk->bhv", self.state, q) * SCALE


class Kernel:
    """The states of `layers` layers and the kernel that reads and updates them.

    `run(layer, token)` handles one token; `token` counts within `cycle`, after which the pattern of writes repeats.
    """

    cycle = 1
    per_key = False  # Kimi Delta Attention: one decay per key dimension instead of one per head
    prepared = ""  # what the caller has to prepare, not timed
    note = ""

    def __init__(self, x: Inputs, layers: int):
        self.x, self.count, self.bytes = x, layers, 0

    def pool(self, *shape, dtype) -> torch.Tensor:
        """Memory of one slot per request, and slot 0, in every layer."""
        self.bytes += LAYERS * dtype.itemsize * functools.reduce(int.__mul__, shape)
        return torch.zeros(self.count, self.x.batch + 1, *shape, device="cuda", dtype=dtype)

    def load(self, layer: int, dense: torch.Tensor): ...  # [batch, HEADS, value, key] in float32

    def run(self, layer: int, token: int): ...

    def before(self): ...  # outside the recorded graph, every token

    def after(self): ...

    def expected(self, reference: torch.Tensor) -> torch.Tensor:
        return reference


REGISTRY: dict[str, tuple[str, object]] = {}


def kernel(name: str, environment: str = "main"):
    def register(make):
        REGISTRY[name] = (environment, make)
        return make

    return register


# ---- Loading other people's code


def module(path, replace: dict[str, str] | None = None, package: str | None = None):
    """The Python file `path` of the downloads as a module, with some text replaced."""
    path = DOWNLOADS / path
    text = path.read_text()
    for old, new in (replace or {}).items():
        assert text.count(old) == 1, (path, old, text.count(old))
        text = text.replace(old, new)
    name = f"race_{hashlib.sha256((str(path) + text).encode()).hexdigest()[:12]}"
    if name not in sys.modules:
        loaded = types.ModuleType(f"{package}.{name}" if package else name)
        loaded.__file__, loaded.__package__ = str(path), package or ""
        sys.modules[name] = sys.modules[loaded.__name__] = loaded
        # Triton reads the source of a kernel through `inspect`, which needs a real file.
        copy = Path(os.environ.get("TMPDIR", ".")) / f"{name}.py"
        copy.write_text(text)
        exec(compile(text, copy, "exec"), loaded.__dict__)  # noqa: S102
    return sys.modules[name]


def package_from(folder: str, name: str):
    """A package of the downloads; its folder goes last on the path, so it cannot hide an installed one."""
    if str(DOWNLOADS / folder) not in sys.path:
        sys.path.append(str(DOWNLOADS / folder))
    return importlib.import_module(name)


def cubin(text: str, *flags: str) -> bytes:
    """CUDA source compiled by nvcc, kept next to our own compiled kernels."""
    from lowrank_qwen.sglang_adaptive.cuda import launch

    folder = launch.CACHE / "race"
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / f"{hashlib.sha256('\0'.join([text, *flags]).encode()).hexdigest()}.cu"
    binary = source.with_suffix(".cubin")
    if not binary.exists():
        source.write_text(text)
        options = [*launch.FLAGS, "-w", *flags]
        subprocess.run([launch.NVCC, *options, "--cubin", "-o", binary, source], check=True)
    return binary.read_bytes()


@functools.cache
def cuda_function(text: str, name: str, *flags: str):
    """The kernel whose (mangled) name contains `name`, from CUDA source."""
    from lowrank_qwen.sglang_adaptive.cuda import launch

    binary, function, loaded = cubin(text, *flags), ctypes.c_void_p(), ctypes.c_void_p()
    names = {x.decode() for x in re.findall(rb"\.text\.(_?[A-Za-z0-9_$]+)", binary)}
    found = [x for x in names if name in x]
    assert len(found) == 1, (name, sorted(names))
    torch.cuda.init()
    launch._check(launch._driver().cuModuleLoadData(ctypes.byref(loaded), binary))
    launch._check(launch._driver().cuModuleGetFunction(ctypes.byref(function), loaded, found[0].encode()))
    return function


def start(function, groups, threads, *arguments, scratch_bytes=0):
    from lowrank_qwen.sglang_adaptive.cuda import launch

    launch.launch(function, groups, (threads, 1, 1), *arguments, scratch_bytes=scratch_bytes)


# ---- Dense states, written every token


class Dense(Kernel):
    """One dense state [value, key] per head. `step(kernel, pool)` calls the kernel on the pool of a layer."""

    def __init__(self, x, layers, dtype, step, key_major=False, prepared=""):
        super().__init__(x, layers)
        self.states, self.step = self.pool(HEADS, DIM, DIM, dtype=dtype), step
        self.key_major, self.prepared = key_major, prepared

    def load(self, layer, dense):
        self.states[layer, self.x.slots.long()] = (dense.mT if self.key_major else dense).to(self.states.dtype)

    def run(self, layer, token):
        self.step(self.x, self.states[layer])


def packed(function):
    def step(x, pool):
        function(x.mixed, x.a, x.b, x.A_log, x.dt_bias, SCALE, pool, x.out, x.slots, True)

    return step


def register_dense(name, step, dtypes=(fp32, bf16), environment="main", **options):
    """`step()` gives the function to call, so that nothing is imported before it is used."""
    for dtype in dtypes:

        def make(x, layers, dtype=dtype):
            return Dense(x, layers, dtype, step(), **options)

        kernel(f"{name}, {NAMES[dtype]}", environment)(make)


def sglang_packed():
    from sglang.kernels.ops.attention.fla import fused_recurrent

    return packed(fused_recurrent.fused_recurrent_gated_delta_rule_packed_decode)


def sglang_narrow():
    """sglang#47137: 4 value rows per group of threads instead of 32."""
    from sglang.kernels.ops.attention.fla import fused_recurrent

    tile = {"BV = min(triton.next_power_of_2(V), 8 if use_small_value_tile else 32)": "BV = 4"}
    changed = module(fused_recurrent.__file__, tile, "sglang.kernels.ops.attention.fla")
    return packed(changed.fused_recurrent_gated_delta_rule_packed_decode)


def sglang_cutedsl():
    from sglang.kernels.ops.attention.cutedsl_gdn import cutedsl_fused_sigmoid_gating_delta_rule_update

    def step(x, pool):
        x.out.copy_(
            cutedsl_fused_sigmoid_gating_delta_rule_update(
                x.A_log, x.dt_bias, x.q, x.k, x.v, x.a[:, None], x.b[:, None], pool, x.slots, scale=SCALE
            ).view_as(x.out)
        )

    return step


def flashinfer_pretranspose():
    from flashinfer.gdn_decode import gated_delta_rule_decode_pretranspose

    def step(x, pool):
        gated_delta_rule_decode_pretranspose(
            x.q, x.k, x.v, None, x.A_log, x.a[:, None], x.dt_bias, x.b[:, None], scale=SCALE, output=x.out,
            initial_state=pool, initial_state_indices=x.slots, backend="flashinfer",
        )  # fmt: skip

    return step


def vllm_packed():
    from vllm.third_party.flash_linear_attention.ops import fused_recurrent

    return packed(fused_recurrent.fused_recurrent_gated_delta_rule_packed_decode)


def kernel_forge():
    path = "Baladhurgesh_kernel-forge/kernels/generated/gdn_packed_decode.py"
    return packed(module(path).fused_recurrent_gated_delta_rule_packed_decode)


def tokenspeed():
    package_from("tokenspeed_triton", "tokenspeed_triton")  # their build of Triton
    package_from("lightseekorg_tokenspeed/tokenspeed-kernel/python", "tokenspeed_kernel")
    from tokenspeed_kernel.ops.attention.gdn.triton import triton_gdn_decode_step

    def step(x, pool):
        out = triton_gdn_decode_step(
            x.q, x.k, x.v, A_log=x.A_log, a=x.a[:, None], dt_bias=x.dt_bias, b=x.b[:, None], initial_state=pool,
            initial_state_indices=x.slots, num_householder=1, decay_lower_bound=None, scale=SCALE,
        )  # fmt: skip
        x.out.copy_(out.view_as(x.out))

    return step


register_dense("SGLang, Triton", sglang_packed)
register_dense("SGLang, narrow tile (#47137)", sglang_narrow, (fp32,))
register_dense("SGLang, CuTe DSL", sglang_cutedsl, (fp32,))
register_dense("FlashInfer", flashinfer_pretranspose)
register_dense("vLLM, Triton", vllm_packed, environment="vllm")
register_dense("kernel-forge", kernel_forge, environment="vllm")
register_dense("TokenSpeed, Triton", tokenspeed)


@kernel("FlashInfer, key-major, fp32")
def flashinfer_key_major(x, layers):
    from flashinfer.gdn_decode import gated_delta_rule_decode

    def step(x, pool):
        gated_delta_rule_decode(
            x.q, x.k, x.v, pool[1:], x.A_log, x.a[:, None], x.dt_bias, x.b[:, None], scale=SCALE, output=x.out
        )

    return in_order(Dense(x, layers, fp32, step, key_major=True))


def in_order(dense: Dense) -> Dense:
    """For kernels that take the states of the batch in one block, without a list of slots."""
    dense.x.slots = torch.arange(1, dense.x.batch + 1, dtype=torch.int32, device="cuda")
    return dense


class GatedNorm(Dense):
    """vLLM's compiled kernel also normalises the output and multiplies it with a gate, here sigmoid(20) = 1."""

    note = "also does the norm and gate after it"

    def __init__(self, x, layers, dtype, step):
        super().__init__(x, layers, dtype, step)
        cuda = {"device": "cuda"}
        self.gate = torch.full((x.batch, HEADS, DIM), 20.0, dtype=bf16, **cuda)
        self.weight = torch.ones(DIM, dtype=bf16, **cuda)
        self.starts = torch.arange(x.batch + 1, dtype=torch.int32, **cuda)
        self.accepted = torch.ones(x.batch, dtype=torch.int32, **cuda)

    def run(self, layer, token):
        self.step(self, self.states[layer])

    def expected(self, reference):
        return reference * (reference.square().mean(-1, keepdim=True) + 1e-5).rsqrt()


def vllm_compiled(self: GatedNorm, pool):
    from vllm import _custom_ops

    x = self.x
    _custom_ops.fused_gdn_decode_post_conv_mtp(
        x.mixed, x.a, x.b, x.A_log, x.dt_bias, x.slots[:, None], self.starts, self.accepted, pool, self.gate,
        self.weight, out=x.out[:, 0], scale=SCALE, output_gate_activation="sigmoid",
    )  # fmt: skip


class Strides(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int64) for name in ("mixed", "a", "b", "gate", "slot")]


def vllm_main_16bit(self: GatedNorm, pool):
    folder = DOWNLOADS / "vllm_files/main/csrc/gdn"
    text = (folder / "fused_gdn_decode_16bit_kernel.cu").read_text()
    lists = ["INSTANTIATE_GDN_DECODE_16BIT_RATIOS(__nv_bfloat16)", "INSTANTIATE_GDN_DECODE_16BIT_RATIOS(__half)"]
    for old, new in zip(lists, ["INSTANTIATE_GDN_DECODE_16BIT(__nv_bfloat16, 2)", ""], strict=True):
        assert old in text
        text = text.replace(old, new)
    function = cuda_function(text, "bfloat16Li2ELb1", f"-I{folder}", "-use_fast_math")
    x, tokens = self.x, 1
    blocks = x.batch * HEADS
    prefetch = blocks >= 3 * 4 * torch.cuda.get_device_properties(0).multi_processor_count
    start(
        function, (x.batch, HEADS, 1), 256, x.mixed, x.a, x.b, x.A_log, x.dt_bias, x.slots, self.starts, self.accepted,
        pool, self.gate, self.weight, x.out, KEY_HEADS, HEADS, tokens, 0, ctypes.c_bool(True), SCALE, 1e-5,
        Strides(x.mixed.stride(0), x.a.stride(0), x.b.stride(0), self.gate.stride(0), pool.stride(0)),
        ctypes.c_bool(prefetch), scratch_bytes=tokens * (2 * 192 * 4 + 2 * 256 + 16),
    )  # fmt: skip


kernel("vLLM, compiled, fp32", "vllm")(lambda x, layers: GatedNorm(x, layers, fp32, vllm_compiled))
kernel("vLLM, compiled, bf16", "vllm")(lambda x, layers: GatedNorm(x, layers, bf16, vllm_compiled))
kernel("vLLM main, compiled, bf16")(lambda x, layers: GatedNorm(x, layers, bf16, vllm_main_16bit))


@kernel("vLLM fused CUDA (#73541), bf16")
def vllm_73541(x, layers):
    diff = (DOWNLOADS / "prs/vllm-73541.diff").read_text().split("+++ b/csrc/mamba/gdn_decode_fused.cu")[1]
    lines = [line[1:] for line in diff.split("diff --git")[0].splitlines()[2:]]
    text = "\n".join(lines).split("void gdn_decode_fused_rmsnorm(")[0]
    text = re.sub(r'#include ["<](\.\./|torch/).*', "", text).replace(
        "#include <cmath>", "#include <cmath>\n#include <cstring>"
    )
    word = "const uint16_t*"
    text += (
        "namespace vllm::gdn {\ntemplate __global__ void gdn_decode_fused_rmsnorm_kernel<false, true, false>("
        f"{word}, {word}, {word}, const float*, {word}, {word}, {word}, {word}, {word}, uint16_t*, const int32_t*, uint16_t*, "
        "float, float, float, float, int32_t, int32_t, int32_t, int32_t, int64_t, int64_t, int32_t);\n}\n"
    )
    bias = x.dt_bias.bfloat16()
    x.dt_bias.copy_(bias)  # this kernel takes the bias in bf16
    function, null = cuda_function(text, "gdn_decode_fused_rmsnorm_kernel", "-use_fast_math"), ctypes.c_void_p()

    def step(x, pool):
        # Its caller in vLLM makes these copies too, so they are timed.
        q, k, v = x.q.contiguous(), x.k.contiguous(), x.v.contiguous()
        start(
            function, (HEADS, x.batch, 1), 256, q, k, v, x.A_log, x.a, x.b, bias, null, null, pool, x.slots, x.out,
            1.0, 20.0, SCALE, 1e-6, x.batch, 1, KEY_HEADS, HEADS, ctypes.c_int64(pool.stride(0)),
            ctypes.c_int64(pool.stride(1)), 0,
        )  # fmt: skip

    return Dense(x, layers, bf16, step)


# ---- Entries of the MLSys 2026 kernel contest: float32, 8 heads, normalised q and k, states in one block


def contest(name, step, environment="main"):
    """`step()` gives a function of the contest's arguments; the 32 heads go in as 4 requests of 8 heads."""

    def make(x, layers):
        run = step()
        batch, (q, k) = 4 * x.batch, (y.view(4 * x.batch, 1, 4, DIM) for y in x.normalised)
        v, out = x.contiguous[2].view(batch, 1, 8, DIM), x.out.view(batch, 1, 8, DIM)
        a, b = x.a.view(batch, 1, 8), x.b.view(batch, 1, 8)

        def call(x, pool):
            state = pool[1:].reshape(batch, 8, DIM, DIM)
            run(q, k, v, state, x.A_log[:8], a, x.dt_bias[:8], b, SCALE, out, state)

        return in_order(Dense(x, layers, fp32, call, prepared="normalised q, k"))

    kernel(f"{name}, fp32", environment)(make)


def makora(folder, name, groups, threads, scratch_bytes=0):
    """Contest entries that keep their CUDA source in a Python string."""
    path = DOWNLOADS / folder / "solution/triton/kernel.py"

    def step():
        text = path.read_text().split('_cuda_src = r"""')[1].split('"""')[0]
        text = re.sub(r"#include <(torch|c10)/.*", "", text[: re.search(r"\nvoid launch_", text).start()])
        fast = ["-use_fast_math"] if "use_fast_math" in path.read_text() else []  # as each of them asks for
        function = cuda_function(text, name, *fast)

        def run(q, k, v, state, A_log, a, dt_bias, b, scale, out, new_state):
            count = [q.shape[0]] if "decode_kernel_opt" not in name else []
            start(function, groups(q.shape[0]), threads, q, k, v, state, A_log, a, dt_bias, b, out, new_state, *count,
                  scale, scratch_bytes=scratch_bytes)  # fmt: skip

        return run

    return step


def leaderboard():
    run = makora("yahya010_gdn-decode-leaderboard", "gdn_decode_kernel_opt", lambda batch: (8, 16, batch), 32)
    function = run()
    from lowrank_qwen.sglang_adaptive.cuda import launch

    def step(*arguments):  # its groups are 32 x 4 threads, not 128 x 1
        original = launch.launch

        def two_dimensional(kernel, groups, threads, *rest, scratch_bytes=0):
            original(kernel, groups, (32, 4, 1), *rest, scratch_bytes=scratch_bytes)

        launch.launch = two_dimensional
        try:
            function(*arguments)
        finally:
            launch.launch = original

    return step


def kachua(x, layers):
    """The winner. Its CUDA source has the numbers of heads as constants, so it runs with ours."""
    folder = DOWNLOADS / "romitjain_kachua-mlsys/gdn_decode_qk4_v8_d128_k_last/solution/cuda"
    text = (folder / "kernel.cu").read_text()
    for old, new in {"kNumQKHeads = 4;": "kNumQKHeads = 16;", "kNumVHeads = 8;": "kNumVHeads = 32;"}.items():
        assert text.count(old) == 1
        text = text.replace(old, new)
    rows = 2 if x.batch == 1 else 4 if x.batch <= 4 else 8  # as its launcher chooses
    function = cuda_function(text, f"gdn_v5ILi{rows}E")

    def step(x, pool):
        state = pool[1:]
        start(function, (DIM // rows, x.batch * HEADS, 1), 32, *x.normalised, x.contiguous[2], state, x.A_log, x.a,
              x.dt_bias, x.b, x.out, state, x.batch, HEADS, KEY_HEADS, DIM, DIM, SCALE)  # fmt: skip

    return in_order(Dense(x, layers, fp32, step, prepared="normalised q, k"))


def simplest(x, layers):
    """Its author: "correct, not fast"."""
    text = (DOWNLOADS / "ccs1112_gated-delta-net-kernels/solution/cuda/kernel.cu").read_text()
    function = cuda_function(text, "gdn_decode_kernel")

    def step(x, pool):
        state = pool[1:]
        start(function, (x.batch, HEADS, 1), DIM, x.out, state, *x.normalised, x.contiguous[2], state, x.A_log, x.a,
              x.dt_bias, x.b, SCALE)  # fmt: skip

    return in_order(Dense(x, layers, fp32, step, prepared="normalised q, k"))


def tuned_by_hand():
    source = module("maiaryan_group08-gdn-kernels/kernels/human_v2_tuned.py")
    text = "#include <cuda_runtime.h>\n#include <cstddef>\n" + source.build_source({})
    function = cuda_function(text, "gdn_decode")

    def run(q, k, v, state, A_log, a, dt_bias, b, scale, out, new_state):
        (groups,), (threads,) = source.launch_config(q.shape[0])
        start(
            function, (groups, 1, 1), threads, q, k, v, state, A_log, a, dt_bias, b, scale, out, new_state, q.shape[0]
        )

    return run


def python_entry(path, name):
    return lambda: getattr(module(path), name)


kernel("contest: kachua (winner), fp32")(kachua)
kernel("contest: ccs1112, fp32")(simplest)
contest("contest: yahya010, leaderboard", leaderboard)
contest("contest: yahya010, makora", makora("yahya010_gdn-decode-makora", "gated_delta_decode_kernel",
        lambda batch: (batch * 8 * 16, 1, 1), 256, (2 * DIM + 7) * 4))  # fmt: skip
contest("contest: maiaryan, tuned", tuned_by_hand)
contest(
    "contest: samanamp, Triton",
    python_entry("samanamp_gated-delta-network-kernel/solution/triton/kernel.py", "tritonGDN"),
)
contest("contest: KarnbirKhera, CuTe DSL",
        python_entry("KarnbirKhera_KarnbirKhera-MLSys2026-gdn_decode/solution/python/main.py", "run"))  # fmt: skip
contest("contest: Weili-0234, cuTile",
        python_entry("Weili-0234_gdn-decode-kernel-cutile-mlsys-26-fib/solution/triton/kernel.py", "kernel"))  # fmt: skip


@kernel("FlashGDN, fp32")
def flash_gdn(x, layers):
    text = (DOWNLOADS / "BranchingNLP_FlashGDN/flashgdn/flashgdn_kernel.cuh").read_text().replace("#pragma once", "")
    function = cuda_function(text, "gdn_recurrent_kernelILi128E")
    q, k, v, beta, decay = (
        torch.zeros(shape, device="cuda") for shape in [(x.batch, HEADS, DIM)] * 3 + [(x.batch, HEADS)] * 2
    )
    draw = x.draw

    def prepare():
        draw()
        for y, source in zip((q, k), x.normalised, strict=True):
            y.copy_(source[:, 0].repeat_interleave(HEADS // KEY_HEADS, 1))
        v.copy_(x.v[:, 0])
        beta.copy_(x.b.float().sigmoid())
        decay.copy_(-x.A_log.exp() * torch.nn.functional.softplus(x.a.float() + x.dt_bias))

    x.draw = prepare
    prepare()
    out = torch.zeros(x.batch, HEADS, DIM, device="cuda")

    def step(x, pool):
        state = pool[1:]
        start(
            function, (x.batch * HEADS, 1, 1), DIM, q, k, v, beta, decay, state, out, state, 1, HEADS, DIM, DIM, SCALE
        )
        x.out.copy_(out.view_as(x.out))

    return in_order(Dense(x, layers, fp32, step, key_major=True, prepared="fp32 q, k, v, decay, beta"))


@kernel("h100_gdn_cuda, bf16")
def h100_gdn_cuda(x, layers):
    """kingsleykimm/h100_gdn_cuda, built by `fetch_kernels.sh`. Reads with the copy engine; writes to a new state."""
    folder = DOWNLOADS / "kingsleykimm_h100_gdn_cuda"
    os.environ["JIT_CACHE_DIR"] = str(folder / "cache")
    code = package_from(f"{folder.name}/build_race", "gdn_cuda")
    code.init(str(folder / "gdn_cuda"), "/usr/local/cuda")
    beta, decay = (torch.zeros(x.batch, 1, HEADS, device="cuda", dtype=bf16) for _ in range(2))
    draw = x.draw

    def prepare():
        draw()
        beta.copy_(x.b[:, None].float().sigmoid())
        decay.copy_(-x.A_log.exp() * torch.nn.functional.softplus(x.a[:, None].float() + x.dt_bias))

    x.draw = prepare
    prepare()

    def step(x, pool):
        out, state = code.recurrent_forward(*x.contiguous, pool[1:], beta, decay, is_qk_norm=True, scale=SCALE)
        x.out.copy_(out)
        if layers == 1:  # in the test of the error; the time does not include it, the layers could swap two pools
            pool[1:].copy_(state)

    return in_order(Dense(x, layers, bf16, step, prepared="separate q, k, v; decay, beta"))


# ---- Dense states and a buffer of the last tokens


class Buffered(Kernel):
    """A dense state that is written every WINDOW tokens, each request at its own time, as in a busy server."""

    cycle = WINDOW

    def __init__(self, x, layers, dtype, together=False):
        super().__init__(x, layers)
        offset = 0 if together else torch.arange(x.batch, device="cuda")
        steps = torch.arange(WINDOW, device="cuda")[:, None]
        self.position = ((steps + offset) % WINDOW).expand(WINDOW, x.batch).to(torch.int32).contiguous()
        self.flush = self.position == WINDOW - 1
        if dtype is not None:
            self.states = self.pool(HEADS, DIM, DIM, dtype=dtype)
        self.values = self.pool(HEADS, WINDOW, DIM, dtype=bf16)
        self.keys = self.pool(KEY_HEADS, WINDOW, DIM, dtype=bf16)
        self.gates = self.pool(HEADS, WINDOW, dtype=fp32)

    def load(self, layer, dense):
        self.states[layer, self.x.slots.long()] = dense.to(self.states.dtype)

    def arguments(self, layer):
        x = self.x
        return (x.mixed, x.a, x.b, x.A_log, x.dt_bias, SCALE, self.states[layer], self.values[layer],
                self.keys[layer], self.gates[layer], x.out, x.slots)  # fmt: skip


class SGLangBuffered(Buffered):
    def run(self, layer, token):
        from sglang.kernels.ops.attention.linear import fused_recurrent_linear_replayssm as linear

        linear.fused_recurrent_linear_replayssm_decode(
            *self.arguments(layer), self.position[token], use_qk_l2norm_in_kernel=True
        )


class VLLMBuffered(Buffered):
    def function(self):
        from vllm.third_party.flash_linear_attention.ops import fused_recurrent_replayssm

        return fused_recurrent_replayssm.fused_recurrent_gated_delta_rule_replayssm

    def run(self, layer, token):
        flush = self.flush[token].to(torch.int8)
        self.function()(*self.arguments(layer), self.position[token], flush, use_qk_l2norm_in_kernel=True)


class VLLMMainBuffered(VLLMBuffered):
    """vLLM's main branch reads the state and the buffer apart, instead of first adding them up."""

    def function(self):
        path = "vllm_files/main/vllm/third_party/flash_linear_attention/ops/fused_recurrent_replayssm.py"
        package = "vllm.third_party.flash_linear_attention.ops"
        return module(path, package=package).fused_recurrent_gated_delta_rule_replayssm


for dtype in (fp32, bf16):
    kernel(f"SGLang, buffered, {NAMES[dtype]}")(lambda x, layers, dtype=dtype: SGLangBuffered(x, layers, dtype))
    kernel(f"vLLM, ReplaySSM, {NAMES[dtype]}", "vllm")(lambda x, layers, dtype=dtype: VLLMBuffered(x, layers, dtype))
    kernel(f"vLLM main, ReplaySSM, {NAMES[dtype]}", "vllm")(
        lambda x, layers, dtype=dtype: VLLMMainBuffered(x, layers, dtype)
    )


@kernel("hybrid-llm-serving, buffered, bf16")
class HybridServing(Buffered):
    """Noman654/hybrid-llm-serving: writes back in a kernel of its own, for only the requests whose turn it is."""

    def __init__(self, x, layers):
        super().__init__(x, layers, bf16)
        self.scratch = torch.zeros(x.batch, KEY_HEADS, 2 * WINDOW + 1, device="cuda")
        self.rows = torch.zeros(WINDOW, x.batch, dtype=torch.int32, device="cuda")
        self.counts = self.flush.sum(1).to(torch.int32)
        for token, count in enumerate(self.counts.tolist()):
            self.rows[token, :count] = self.flush[token].nonzero().flatten()
        self.most = int(self.counts.max())

    def run(self, layer, token):
        launch = package_from("Noman654_hybrid-llm-serving/kernels/replay", "gdn_replay_launch")
        x = self.x
        launch.gdn_replay_decode7(
            x.mixed, x.a, x.b, x.A_log, x.dt_bias, SCALE, self.states[layer], self.keys[layer], self.values[layer],
            self.gates[layer], x.out, x.slots, self.position[token], self.flush[token], cd=self.scratch,
            flush_rows=self.rows[token], n_flush=self.counts[token : token + 1], max_flush=self.most,
        )  # fmt: skip


@kernel("zz774ever, buffered, fp8", "vllm")
class ZZ774Ever(Kernel):
    """FP8 states with one scale per 32 value rows; the buffer keeps the inputs and the query is moved back through it."""

    cycle = WINDOW

    def __init__(self, x, layers):
        super().__init__(x, layers)
        in_order(types.SimpleNamespace(x=x))
        self.code = package_from("zz774ever_fp8-replayssm-gdn-kernel/prototype", "gdn_replayssm_fp8_kernel")
        self.states = self.pool(HEADS, DIM, DIM, dtype=torch.float8_e4m3fn)[:, 1:]
        self.scales = self.pool(HEADS, DIM // 32, dtype=torch.float16)[:, 1:]
        self.scales.fill_(1)
        self.keys = self.pool(WINDOW, KEY_HEADS, DIM, dtype=bf16)[:, 1:]
        self.values = self.pool(WINDOW, HEADS, DIM, dtype=bf16)[:, 1:]
        self.gates, self.betas = (self.pool(WINDOW, HEADS, dtype=fp32)[:, 1:] for _ in range(2))
        count = torch.arange(WINDOW, dtype=torch.int32, device="cuda")[:, None].expand(WINDOW, x.batch).contiguous()
        self.position, self.length = count, count + 1
        self.flush = torch.ones(x.batch, dtype=torch.bool, device="cuda")
        self.query = torch.zeros(x.batch, KEY_HEADS, DIM, dtype=bf16, device="cuda")
        self.moved = torch.zeros(x.batch, HEADS, DIM, device="cuda")
        self.weights = torch.zeros(x.batch, HEADS, WINDOW, device="cuda")

    def load(self, layer, dense):
        scale = (dense.unflatten(2, (-1, 32)).abs().amax((-1, -2)) / 448).clamp(1e-7).half()
        self.scales[layer] = scale
        self.states[layer] = (dense / scale.float().repeat_interleave(32, 2)[..., None]).to(torch.float8_e4m3fn)

    def run(self, layer, token):
        x, last = self.x, token == WINDOW - 1
        ring = self.keys[layer], self.values[layer], self.gates[layer], self.betas[layer]
        self.code.gdn_prep_ring(x.mixed, x.a, x.b, x.A_log, x.dt_bias, self.position[token], self.query, *ring)
        rest = self.states[layer], self.scales[layer], self.query, *ring, self.length[token]
        if last:
            self.code.gdn_replay_fp8(*rest, self.flush, out=x.out[:, 0])
        else:
            self.code.gdn_replay_fp8_split(*rest, self.moved, self.weights, out=x.out[:, 0])


@kernel("ReplaySSM authors, CuTe DSL, fp8")
class ReplaySSMByte(Kernel):
    """Its read step only: the kernel that writes the states back uses instructions of Blackwell."""

    prepared = "separate q, k, v"
    note = "without writing back, which needs Blackwell"
    cycle = WINDOW - 1

    def __init__(self, x, layers):
        super().__init__(x, layers)
        package_from("only", "low_precision")  # a link to that folder alone: the repository also has a copy of vLLM
        self.function = importlib.import_module("low_precision.gdn.fp8_nonflush").gdn_fp8_nonflush
        self.states = self.pool(HEADS, DIM, DIM, dtype=torch.uint8)
        self.scales = self.pool(HEADS, DIM, dtype=fp32)
        self.scales.fill_(1)
        half = torch.float16
        self.exact = self.pool(HEADS, DIM, DIM, dtype=half)  # the state that the fp8 one is a copy of, only written
        self.updates = self.pool(HEADS, WINDOW, DIM, dtype=half)
        self.values = self.pool(HEADS, WINDOW, DIM, dtype=bf16)
        self.keys = self.pool(KEY_HEADS, WINDOW, DIM, dtype=bf16)
        self.gates, self.betas = (self.pool(HEADS, WINDOW, dtype=fp32) for _ in range(2))
        self.position = torch.arange(WINDOW, dtype=torch.int32, device="cuda")[:, None].repeat(1, x.batch)
        self.flush = torch.zeros(x.batch, dtype=torch.int8, device="cuda")

    def load(self, layer, dense):
        slots = self.x.slots.long()
        scale = (dense.abs().amax(-1) / 448).clamp(1e-12)
        self.exact[layer, slots], self.scales[layer, slots] = dense.half(), scale
        self.states[layer, slots] = (dense / scale[..., None]).to(torch.float8_e4m3fn).view(torch.uint8)

    def run(self, layer, token):
        x = self.x
        self.function(
            *(y[:, 0] for y in x.contiguous), x.a, x.b, x.A_log, x.dt_bias, SCALE, self.updates[layer],
            self.values[layer], self.keys[layer], self.gates[layer], self.betas[layer], self.states[layer],
            self.scales[layer], x.slots, self.position[token], self.flush, x.out[:, 0],
        )  # fmt: skip

    def write_back(self, layer):
        """Ours, for the test of the read step: add up the buffer in float32 after `cycle` tokens."""
        slots = self.x.slots.long()
        keys, gates = (y[layer, slots][:, :, : self.cycle].float() for y in (self.keys, self.gates))
        keys = keys * (keys.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        later = gates.flip(-1).cumsum(-1).flip(-1)
        state = self.exact[layer, slots].float() * later[..., 0].exp()[..., None, None]
        weights = (later - gates).exp()[..., None] * self.updates[layer, slots][:, :, : self.cycle].float()
        self.load(layer, state + weights.mT @ keys.repeat_interleave(HEADS // KEY_HEADS, 1))


# ---- 8 bits and fewer, written every token


@kernel("SGLang int8 (#54894)")
class SGLangByte(Kernel):
    def __init__(self, x, layers):
        super().__init__(x, layers)
        parts = (DOWNLOADS / "prs/sglang-54894.diff").read_text().split("\n+++ b/python/sglang/")
        text = "from __future__ import annotations\nimport torch\nimport triton\nimport triton.language as tl\n"
        text += "from sglang.kernels.ops.attention.fla.op import exp\n"
        part = next(part for part in parts if part.startswith("kernels/ops/attention/fla/fused_recurrent.py"))
        for hunk in re.split(r"\n@@ .*", part.split("\ndiff --git")[0])[1:]:
            text += "\n".join(line[1:] for line in hunk.splitlines() if line.startswith("+")) + "\n"
        path = Path(os.environ.get("TMPDIR", ".")) / "sglang_54894.py"
        path.write_text(text)
        self.code = module(path)
        self.states = self.pool(HEADS, DIM, DIM, dtype=torch.int8)
        self.scales = self.pool(HEADS, DIM, dtype=fp32)
        self.scales.fill_(1)

    def load(self, layer, dense):
        self.code.gdn_quant_scatter_int8_ssm(dense, self.states[layer], self.scales[layer], self.x.slots)

    def run(self, layer, token):
        x = self.x
        self.code.fused_recurrent_gdn_int8_packed_decode(
            x.mixed, x.a, x.b, x.A_log, x.dt_bias, SCALE, self.states[layer], self.scales[layer], x.out, x.slots
        )


@kernel("vLLM int8 storage (#75885)", "vllm")
class VLLMByte(SGLangByte):
    """Three kernels per token: unpack the states of the batch into float32, vLLM's normal update, pack them again."""

    def __init__(self, x, layers):
        Kernel.__init__(self, x, layers)
        self.code = module("vllm_files/ssm_state_quantization.py")
        self.states = self.pool(HEADS, DIM, DIM, dtype=torch.int8)
        self.scales = self.pool(HEADS, DIM, dtype=fp32)
        cuda = {"dtype": torch.int32, "device": "cuda"}
        self.padded = torch.cat([torch.zeros(1, **cuda), x.slots])
        self.local, self.starts = torch.arange(1, x.batch + 1, **cuda), torch.arange(x.batch + 1, **cuda)

    def load(self, layer, dense):
        self.code.quantize_ssm_state(dense, self.states[layer], self.scales[layer], self.x.slots)

    def run(self, layer, token):
        from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
            fused_sigmoid_gating_delta_rule_update,
        )

        x, states, scales = self.x, self.states[layer], self.scales[layer]
        work = self.code.dequantize_ssm_state(states, scales, self.padded, self.padded > 0)
        q, k, v = (y.transpose(0, 1) for y in (x.q, x.k, x.v))
        out, _ = fused_sigmoid_gating_delta_rule_update(
            A_log=x.A_log, a=x.a, b=x.b, dt_bias=x.dt_bias, q=q, k=k, v=v, initial_state=work,
            inplace_final_state=True, cu_seqlens=self.starts, ssm_state_indices=self.local, use_qk_l2norm_in_kernel=True,
        )  # fmt: skip
        self.code.quantize_ssm_state(work[1:], states, scales, x.slots)
        x.out.copy_(out.view_as(x.out))


@kernel("STEPQuant, 6 bits on average")
class StepQuant(Kernel):
    """Each head has 4, 6, 8 or 16 bits per number. The authors choose them by calibration; this split has the same mean.

    The states are packed again after every token by a second stream. As in the authors' own timing of single layers, that
    stream may use the whole GPU and the next layer waits for it; in their server it runs next to the other layers.
    """

    note = "our own split of the bits"

    def __init__(self, x, layers):
        super().__init__(x, layers)
        package_from("Dreamer-Toby_STEPQuant", "stepquant")
        from stepquant.kernels.pool import PackedStatePool
        from stepquant.quantization import QuantizationPlan

        bits = torch.tensor([4] * 12 + [6] * 12 + [8] * 7 + [16], device="cuda", dtype=torch.int32)
        assert bits.float().mean() == 6
        plan = QuantizationPlan(
            "gdn", bits[:, None].expand(HEADS, DIM).contiguous(), torch.ones(HEADS, DIM, device="cuda")
        )
        stream = torch.cuda.Stream()
        self.pools = [PackedStatePool(plan, x.batch + 1, DIM, writeback_stream=stream) for _ in range(layers)]
        self.bytes = LAYERS * self.pools[0].page_bytes

    def load(self, layer, dense):
        self.pools[layer].encode(dense.mT, self.x.slots.long())

    def run(self, layer, token):
        x, pool = self.x, self.pools[layer]
        out = pool.step(
            x.q, x.k, x.v, x.a, x.b, x.slots.long(), normalize=True, scale=SCALE, a_log=x.A_log, dt_bias=x.dt_bias
        )
        x.out.copy_(out.view_as(x.out))
        pool.wait()


@kernel("deltanet-triton-autoresearch, int8")
class AutoResearch(Kernel):
    prepared = "normalised q, k for all 32 heads, decay, beta"

    def __init__(self, x, layers):
        super().__init__(x, layers)
        in_order(types.SimpleNamespace(x=x))
        folder = "danialhasan_inference-engineering/experiments/deltanet-triton-autoresearch"
        package_from(folder, "reference")
        self.code = module(f"{folder}/kernels/deltanet_triton.py")
        self.states = self.pool(HEADS, DIM, DIM, dtype=torch.int8)[:, 1:].flatten(1, 2)
        self.scales = self.pool(HEADS, DIM, DIM // 32, dtype=fp32)[:, 1:].flatten(1, 2)
        self.scales.fill_(1)
        rows = x.batch * HEADS
        self.q, self.k, self.v, self.out = (torch.zeros(rows, DIM, dtype=bf16, device="cuda") for _ in range(4))
        self.decay, self.beta = (torch.zeros(rows, device="cuda") for _ in range(2))
        draw = x.draw

        def prepare():
            draw()
            for y, source in zip((self.q, self.k), (x.q, x.k), strict=True):
                y.copy_(source[:, 0].repeat_interleave(HEADS // KEY_HEADS, 1).flatten(0, 1))
            self.v.copy_(x.v.flatten(0, 2))
            self.beta.copy_(x.b.float().sigmoid().flatten())
            gate = torch.nn.functional.softplus(x.a.float() + x.dt_bias)
            self.decay.copy_((-x.A_log.exp() * gate).flatten())

        x.draw = prepare
        prepare()

    def load(self, layer, dense):
        tiles = dense.mT.flatten(0, 1).unflatten(-1, (-1, 32))
        scale = tiles.abs().amax(-1).clamp(1e-8) / 127
        self.scales[layer] = scale
        self.states[layer] = (tiles / scale[..., None]).round().to(torch.int8).flatten(-2)

    def run(self, layer, token):
        states, scales = self.states[layer], self.scales[layer]
        vectors = [self.q, self.k, self.v]
        self.code._deltanet_int8_state_step_kernel[(states.shape[0], DIM // 32)](
            states, scales, states, scales, *vectors, self.decay, self.beta, self.out, *states.stride(),
            *scales.stride(), *(stride for y in (*vectors, self.out) for stride in y.stride()), SCALE, 1e-6, D_K=DIM,
            D_V=DIM, BLOCK_K=DIM, BLOCK_V=32, USE_L2NORM=True, num_warps=4, num_stages=2,
        )  # fmt: skip
        self.x.out.copy_(self.out.view_as(self.x.out))


# ---- Kimi Delta Attention: the same update with one decay per key dimension


class PerKey(Dense):
    per_key = True


def sglang_kda(x, layers, dtype):
    from sglang.kernels.ops.attention.fla import fused_recurrent

    def step(x, pool):
        fused_recurrent.fused_recurrent_kda_packed_decode(
            x.mixed, x.a_keys.flatten(1), x.b, x.A_log, x.dt_bias_keys.flatten(), SCALE, pool, x.out, x.slots, True
        )

    return PerKey(x, layers, dtype, step)


def cula(x, layers, dtype):
    package_from("inclusionAI_cuLA", "cula")
    from cula.ops.kda.decode.cute import kda_packed_decode

    def step(x, pool):
        kda_packed_decode(
            x.mixed, x.a_keys, x.b, A_log=x.A_log, dt_bias=x.dt_bias_keys, state=pool, state_indices=x.slots, out=x.out,
            scale=SCALE,
        )  # fmt: skip

    return PerKey(x, layers, dtype, step)


for dtype in (fp32, bf16):
    kernel(f"KDA: SGLang, Triton, {NAMES[dtype]}")(functools.partial(sglang_kda, dtype=dtype))
    kernel(f"KDA: cuLA, CuTe DSL, {NAMES[dtype]}")(functools.partial(cula, dtype=dtype))


# ---- Ours and LeapQuant, through the store that `buffer_speed.py` times


class Stored(Kernel):
    """A store of the server. It writes back between two tokens, for all requests at once, outside the graph."""

    def __init__(self, x, layers, store, period):
        super().__init__(x, LAYERS)
        self.store, self.period = store, period
        self.slots = x.slots
        self.bytes = store.pool.nbytes // (x.batch + 1)

    def load(self, layer, dense):
        self.store.compress(slice(layer, layer + 1), self.slots, dense[None])

    def run(self, layer, token):
        x = self.x
        self.store.decode(layer, x.mixed, x.a, x.b, x.A_log, x.dt_bias, x.slots, x.out[:, 0])

    def before(self):
        self.store.before_decode()

    def after(self):
        self.store.after_decode(self.slots)


def ours(x, layers, dtype, average, period=8):
    os.environ.setdefault("LOWRANK_QWEN_ADAPTIVE", "adaptive-u16-rebasis-bf16")
    import buffer_speed

    if dtype is bf16:
        store = buffer_speed.delayed_store(x.batch, buffer_speed.uneven_ranks(average, (4, 8)), period, "rebasis")
    else:
        store = buffer_speed.int8_store(x.batch, average, period)
    return Stored(x, layers, store, period)


for average in (16, 12):
    kernel(f"ours, average {average}, bf16")(functools.partial(ours, dtype=bf16, average=average))
    kernel(f"ours, average {average}, int8")(functools.partial(ours, dtype=torch.int8, average=average))


@kernel("LeapQuant, int8", "leapquant")
def leapquant(x, layers):
    os.environ.setdefault("LOWRANK_QWEN_ADAPTIVE", "adaptive-u16-rebasis-bf16")
    from lowrank_qwen.sglang_baselines.leapquant_store import LeapQuantStore

    pool = torch.zeros(LAYERS, x.batch + 1, HEADS, DIM, DIM, device="cuda")
    made = Stored(x, layers, LeapQuantStore(pool, KEY_HEADS, WINDOW), WINDOW)
    per_head = DIM * DIM + 2 * DIM * 4 + 4 * 2 * DIM * 2  # int8 numbers, their scales, 4 extra rows in fp16
    made.bytes = LAYERS * HEADS * (per_head + WINDOW * (2 * DIM * 2 + 4) + 8)
    return made
