"""Models with Kimi Delta Attention (KDA), read from disk one layer at a time: one GPU is enough for any size.

Kimi K3 has 1.6 TB of weights. To measure what its states cost at every rank (`lowrank_qwen.calibrate`), all texts go through
layer 0, then through layer 1, and so on, and the gradients come back the same way. Only one layer is on the GPU at any
time; what goes in and out of the layers waits in main memory. The weights are read twice.

`open_model` knows Kimi K3 and K3.1, Kimi Linear and GLM-5.3-Flash. A `Model` maps a `Carry`, the tensors that one layer hands to the
next, through its layers. The KDA states of a layer are computed by a `Rule`, as in `kda_reference`.
"""

from __future__ import annotations

import contextlib
import functools
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from lowrank_qwen import kda

Carry = tuple[torch.Tensor, ...]
Rule = Callable[..., torch.Tensor]
"""`rule(query, key, value, log_decay, beta)`: the outputs `[heads, tokens, value_dim]` of one KDA layer on one text.

The arguments are those of `kda.run`, `[heads, tokens, ...]`, in float32."""
Layer = Callable[[Carry, Rule], Carry]

KIMI, GLM = ("kimi_k3", "kimi_k31", "kimi_linear"), ("glm5_next",)
KDA_MODELS = KIMI + GLM
INDEX = "model.safetensors.index.json"


def dense(*tokens) -> torch.Tensor:
    return kda.run(*tokens)[0]


def _file(model: str | Path, name: str) -> Path:
    """A file of a model, given by folder or Hugging Face name. Downloads it if it is not there yet."""
    return Path(model) / name if Path(model).is_dir() else Path(hf_hub_download(str(model), name))


def read_config(model: str | Path) -> dict:
    return json.loads(_file(model, "config.json").read_text())


def _unpack_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """4-bit numbers, two per byte (the lower half first), in groups of 32 that share an exponent."""
    sizes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=packed.device)
    numbers = torch.cat([sizes, -sizes])
    values = numbers[torch.stack([packed & 15, packed >> 4], dim=-1).flatten(-2).int()]
    return (values.unflatten(-1, (-1, 32)) * torch.exp2(scale.float() - 127)[..., None]).flatten(-2).bfloat16()


def _unpack_fp8(weight: torch.Tensor, scale: torch.Tensor, block: int = 128) -> torch.Tensor:
    """8-bit floats with a factor per block of 128 x 128."""
    rows, columns = weight.shape
    factors = scale.float().repeat_interleave(block, 0)[:rows].repeat_interleave(block, 1)[:, :columns]
    return (weight.float() * factors).bfloat16()


class Checkpoint:
    def __init__(self, model: str | Path, device: str):
        self.model, self.device = model, device
        self.files = json.loads(_file(model, INDEX).read_text())["weight_map"]
        (embedding,) = [name for name in self.files if name.endswith("embed_tokens.weight")]
        self.prefix = embedding.removesuffix("embed_tokens.weight")
        """Of the language model's layers. Models that also see pictures have a longer one."""
        self.head_prefix = self.prefix.removesuffix("model.")

    def by_file(self, wanted: Callable[[str], bool]) -> dict[str, list[str]]:
        """The names of the wanted tensors in every file that has some."""
        found: dict[str, list[str]] = {}
        for name, file in self.files.items():
            if wanted(name):
                found.setdefault(file, []).append(name)
        return found

    def open(self, file: str):
        return safe_open(_file(self.model, file), framework="pt", device=self.device)

    def tensors(self, wanted: Callable[[str], bool]):
        """Name and value of all wanted tensors, one by one, unpacked to bfloat16 if they are quantized."""
        by_file = self.by_file(lambda name: wanted(name) and not name.endswith(("weight_scale", "weight_scale_inv")))
        with contextlib.ExitStack() as stack:

            @functools.cache
            def opened(file: str):
                return stack.enter_context(self.open(file))

            def get(name: str) -> torch.Tensor:  # a weight and its factors may be in two files
                return opened(self.files[name]).get_tensor(name)

            for names in by_file.values():
                for name in names:
                    tensor, stem = get(name), name.removesuffix("_packed")
                    if stem != name:
                        yield stem, _unpack_mxfp4(tensor, get(f"{stem}_scale"))
                    elif f"{name}_scale_inv" in self.files:
                        yield name, _unpack_fp8(tensor, get(f"{name}_scale_inv"))
                    else:
                        yield name, tensor

    def layer(
        self, index: int, experts: re.Pattern, count: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """The tensors of a layer by name, and those of its experts stacked. `experts` finds number and kind in a name."""
        prefix = f"{self.prefix}layers.{index}."
        plain, stacked, seen = {}, {}, {}
        for name, tensor in self.tensors(lambda name: name.startswith(prefix)):
            name = name.removeprefix(prefix)
            if match := experts.fullmatch(name):
                number, kind = int(match[1]), match[2]
                if kind not in stacked:
                    stacked[kind], seen[kind] = tensor.new_empty(count, *tensor.shape), 0
                stacked[kind][number], seen[kind] = tensor, seen[kind] + 1
            else:
                plain[name] = tensor
        if not plain or any(n != count for n in seen.values()):
            raise ValueError(f"{self.model} has no complete layer {index}")
        return plain, stacked

    def outer(self, *names: str) -> list[torch.Tensor]:
        """Tensors that belong to no layer, by the end of their names."""
        full = [
            next(name for name in self.files if name in (end, self.prefix + end, self.head_prefix + end))
            for end in names
        ]
        found = dict(self.tensors(lambda name: name in full))
        return [found[name] for name in full]


class Model:
    """What the families share. `layers` cuts the model after so many layers; its head then reads what comes out there."""

    def __init__(self, path: str | Path, config: dict, layers: int | None, device: str):
        self.path, self.device = path, device
        self.config = SimpleNamespace(**(config.get("text_config") or config))
        self.checkpoint = Checkpoint(path, device)
        self.layers = min(layers or self.config.num_hidden_layers, self.config.num_hidden_layers)
        linear = self.config.linear_attn_config
        self.heads, self.gate_bound = linear["num_heads"], linear.get("gate_lower_bound")
        self.kda_layers = [i for i in self._kda_layers(linear["kda_layers"]) if i < self.layers]
        if linear["head_dim"] != 128:
            raise ValueError("uneven ranks need states of 128 x 128 numbers per head")
        if not self.kda_layers:
            raise ValueError(f"no KDA layer among the first {self.layers}")

    def _kda_layers(self, listed: list[int]) -> list[int]:
        return listed

    def embed(self, tokens: torch.Tensor) -> Carry:
        """The input of the first layer, for a text `[tokens]`."""
        raise NotImplementedError

    def load(self, index: int) -> Layer:
        raise NotImplementedError

    def logits(self, carry: Carry) -> torch.Tensor:
        """`[tokens, words]`, from the output of the last layer."""
        raise NotImplementedError


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    y = x.float()
    return (weight.float() * y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()


class Kimi(Model):
    """Kimi K3, K3.1 and Kimi Linear, written after `modeling_kimi_linear.py` in the repository of Kimi K3.

    A carry is the running sum of the layers' outputs `[tokens, size]`, and in K3 the sums of all finished blocks of 12
    layers (attention residuals): every layer reads a mixture of them.

    The full-attention layers of K3.1 only read the 2,048 best tokens. They read all of them here, which is the same for
    texts up to that length.
    """

    EXPERTS = re.compile(r"block_sparse_moe\.experts\.(\d+)\.(w[123])\.weight")

    def __init__(self, *args):
        super().__init__(*args)
        c = self.config
        self.eps, self.block = c.rms_norm_eps, getattr(c, "attn_res_block_size", None)
        assert c.mla_use_nope and c.moe_renormalize and c.moe_router_activation_func == "sigmoid", (
            "another kind of Kimi"
        )
        assert c.num_expert_group == 1 and c.moe_layer_freq == 1 and c.hidden_act in ("silu", "situ"), (
            "another kind of Kimi"
        )
        (self.embedding,) = self.checkpoint.outer("embed_tokens.weight")
        outer = ["norm.weight", "lm_head.weight"]
        self.outer = self.checkpoint.outer(
            *outer, *(f"output_attn_res_{x}.weight" for x in ("proj", "norm") if self.block)
        )

    def _kda_layers(self, listed):
        return [i - 1 for i in listed]  # they count from 1

    def embed(self, tokens):
        return (self.embedding[tokens],)

    def logits(self, carry):
        norm, head, *mixing = self.outer
        return F.linear(rms_norm(self._mixed(carry, *mixing) if self.block else carry[0], norm, self.eps), head)

    def _mixed(self, carry: Carry, proj: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
        total, *blocks = carry
        parts = torch.stack([*blocks, total], dim=1).float()  # [tokens, parts, size]
        scores = (parts * torch.rsqrt(parts.square().mean(-1, keepdim=True) + self.eps)) @ (
            norm.float() * proj[0].float()
        )
        return (scores.softmax(-1)[:, None] @ parts)[:, 0].to(total.dtype)

    def _gated(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.config.hidden_act == "silu":
            return F.silu(gate) * up
        beta, linear_beta, dtype = self.config.activation_situ_beta, self.config.activation_situ_linear_beta, up.dtype
        gate, up = gate.float(), up.float()
        up = linear_beta * torch.tanh(up / linear_beta) if linear_beta else up
        return (beta * torch.tanh(gate / beta) * torch.sigmoid(gate) * up).to(dtype)

    def load(self, index):
        w, experts = self.checkpoint.layer(index, self.EXPERTS, self.config.num_experts)
        attention = self._kda if index in self.kda_layers else self._full_attention
        feed_forward = (
            functools.partial(self._experts, w, experts) if experts else functools.partial(self._mlp, w, "mlp")
        )

        def layer(carry: Carry, rule: Rule) -> Carry:
            total, *blocks = carry
            mixed = total
            if self.block:
                if blocks:
                    mixed = self._mixed(carry, w["self_attention_res_proj.weight"], w["self_attention_res_norm.weight"])
                if index % self.block == 0:
                    blocks, total = [*blocks, total], None
            x = attention(w, rms_norm(mixed, w["input_layernorm.weight"], self.eps), rule)
            total = x if total is None else total + x
            mixed = total
            if self.block:
                mixed = self._mixed((total, *blocks), w["mlp_res_proj.weight"], w["mlp_res_norm.weight"])
            return total + feed_forward(rms_norm(mixed, w["post_attention_layernorm.weight"], self.eps)), *blocks

        return layer

    def _mlp(self, w, name, x):
        gate, up, down = (w[f"{name}.{part}_proj.weight"] for part in ("gate", "up", "down"))
        return F.linear(self._gated(F.linear(x, gate), F.linear(x, up)), down)

    def _experts(self, w, experts, x):
        name = "block_sparse_moe"
        scores = F.linear(x.float(), w[f"{name}.gate.weight"].float()).sigmoid()
        best = (
            (scores + w[f"{name}.gate.e_score_correction_bias"].float()).topk(self.config.num_experts_per_token).indices
        )
        shares = scores.gather(1, best)
        shares = shares / (shares.sum(-1, keepdim=True) + 1e-20) * self.config.routed_scaling_factor

        latent = f"{name}.routed_expert_down_proj.weight" in w
        inner = F.linear(x, w[f"{name}.routed_expert_down_proj.weight"]) if latent else x
        y, flat = torch.zeros_like(inner, dtype=torch.float32), best.flatten()
        order = flat.argsort(stable=True)
        sizes = flat.bincount(minlength=self.config.num_experts).tolist()
        for number, places in enumerate(order.split(sizes)):
            if len(places):
                tokens = places // best.shape[1]
                mine = inner[tokens]
                gate, down, up = (experts[kind][number] for kind in ("w1", "w2", "w3"))
                mine = F.linear(self._gated(F.linear(mine, gate), F.linear(mine, up)), down)
                y = y.index_add(0, tokens, mine * shares.flatten()[places, None])
        y = y.to(x.dtype)
        if latent:
            y = rms_norm(y, w[f"{name}.routed_expert_norm.weight"], self.eps) if self.config.latent_moe_use_norm else y
            y = F.linear(y, w[f"{name}.routed_expert_up_proj.weight"])
        return y + self._mlp(w, f"{name}.shared_experts", x) if self.config.num_shared_experts else y

    def _full_attention(self, w, x, rule):
        c, w = self.config, {name.removeprefix("self_attn."): tensor for name, tensor in w.items()}
        if "q_a_proj.weight" in w:
            q = F.linear(
                rms_norm(F.linear(x, w["q_a_proj.weight"]), w["q_a_layernorm.weight"], 1e-6), w["q_b_proj.weight"]
            )
        else:
            q = F.linear(x, w["q_proj.weight"])
        q = q.unflatten(-1, (c.num_attention_heads, -1)).transpose(0, 1)
        latent, more_key = F.linear(x, w["kv_a_proj_with_mqa.weight"]).split(
            [c.kv_lora_rank, c.qk_rope_head_dim], dim=-1
        )
        kv = F.linear(rms_norm(latent, w["kv_a_layernorm.weight"], 1e-6), w["kv_b_proj.weight"])
        k, v = (
            kv.unflatten(-1, (c.num_attention_heads, -1))
            .transpose(0, 1)
            .split([c.qk_nope_head_dim, c.v_head_dim], dim=-1)
        )
        k = torch.cat([k, more_key.expand(len(k), -1, -1)], dim=-1)
        y = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0].transpose(0, 1).flatten(1)
        if getattr(c, "mla_use_output_gate", False):
            y = y * F.linear(x, w["g_proj.weight"]).sigmoid()
        return F.linear(y, w["o_proj.weight"])

    def _kda(self, w, x, rule):
        w = {name.removeprefix("self_attn."): tensor for name, tensor in w.items()}

        def by_head(y):  # [heads, tokens, 128]
            return y.unflatten(-1, (self.heads, -1)).transpose(0, 1).float()

        def convolved(name):
            y, weight = F.linear(x, w[f"{name}_proj.weight"]).float(), w[f"{name}_conv1d.weight"].float()
            y = F.conv1d(F.pad(y.T, (weight.shape[-1] - 1, 0)), weight.view(len(weight), 1, -1), groups=len(weight))
            return by_head(F.silu(y.T).to(x.dtype))

        gate = by_head(F.linear(F.linear(x, w["f_a_proj.weight"]), w["f_b_proj.weight"]))
        # K3 stores 128 rates and uses the first 96, one per head.
        gate, rate = (
            gate + w["dt_bias"].float().view(self.heads, 1, -1),
            w["A_log"].flatten()[: self.heads].float().exp(),
        )
        rate = rate.view(-1, 1, 1)
        bound = self.gate_bound
        log_decay = -rate * F.softplus(gate) if bound is None else bound * torch.sigmoid(rate * gate)
        beta = F.linear(x, w["b_proj.weight"]).float().sigmoid().T
        query, key = unit(convolved("q")) * 128**-0.5, unit(convolved("k"))
        y = rule(query, key, convolved("v"), log_decay, beta).float()
        gate = w["g_proj.weight"] if "g_proj.weight" in w else None
        gate = (
            F.linear(x, gate) if gate is not None else F.linear(F.linear(x, w["g_a_proj.weight"]), w["g_b_proj.weight"])
        )
        y = rms_norm(y, w["o_norm.weight"], self.eps) * by_head(gate).sigmoid()
        return F.linear(y.transpose(0, 1).flatten(1).to(x.dtype), w["o_proj.weight"])


class Glm(Model):
    """GLM-5.3-Flash, with the layers of transformers. A carry is its four streams `[tokens, 4, size]`."""

    EXPERTS = re.compile(r"mlp\.experts\.(\d+)\.(\w+)_proj\.weight")
    RENAMED = (
        (r"self_attn\.(f_[ab]_proj|dt_bias|A_log)", r"self_attn.forget_gate.\1"),
        (r"hc_(attn|ffn)_(\w+)", r"\1_hc.\2"),
    )
    FLOAT32 = re.compile(r".*(A_log|dt_bias|e_score_correction_bias|_hc\.\w+|conv1d\.weight)")

    def __init__(self, path, config, *args):
        from transformers.models.glm5_next import modeling_glm5_next

        super().__init__(path, config, *args)
        self.code = modeling_glm5_next
        text = {k: v for k, v in config["text_config"].items() if k not in ("model_type", "dtype")}
        self.settings = modeling_glm5_next.Glm5NextTextConfig(**text)
        self.settings._attn_implementation = "sdpa"
        assert set(self.settings.indexer_types) == {"full"}, "attention layers that share their choice of tokens"
        self.embedding, self.norm, self.head = self.checkpoint.outer(
            "embed_tokens.weight", "norm.weight", "lm_head.weight"
        )

    def embed(self, tokens):
        return (self.embedding[tokens][:, None].repeat(1, self.settings.hc_mult, 1),)

    def logits(self, carry):
        return F.linear(rms_norm(carry[0].mean(1), self.norm, self.settings.rms_norm_eps), self.head)

    def load(self, index):
        w, experts = self.checkpoint.layer(index, self.EXPERTS, self.settings.n_routed_experts)
        if experts:
            w["mlp.experts.gate_up_proj"] = torch.cat([experts.pop("gate"), experts.pop("up")], dim=1)
            w["mlp.experts.down_proj"] = experts.pop("down")
        if index in self.kda_layers:
            w["self_attn.conv1d.weight"] = torch.cat([w.pop(f"self_attn.{x}_conv1d.weight") for x in "qkv"])
        for old, new in self.RENAMED:
            w = {re.sub(old, new, name): tensor for name, tensor in w.items()}
        w = {name: tensor.float() if self.FLOAT32.fullmatch(name) else tensor.bfloat16() for name, tensor in w.items()}
        with torch.device("meta"):
            module = self.code.Glm5NextTextDecoderLayer(self.settings, index)
        module.load_state_dict(w, assign=True)
        module.eval().requires_grad_(False)

        def layer(carry: Carry, rule: Rule) -> Carry:
            (streams,) = carry
            everything = torch.ones(1, len(streams), dtype=torch.bool, device=streams.device)
            with self._kda_by(rule):
                return (module(streams[None], attention_mask=everything)[0][0],)

        return layer

    @contextlib.contextmanager
    def _kda_by(self, rule: Rule):
        def chunk(query, key, value, *, g, beta, **_):
            q, k, v, g, b = (x[0].transpose(0, 1).float() for x in (query, key, value, g, beta))
            return rule(unit(q) * 128**-0.5, unit(k), v, g, b).transpose(0, 1)[None].to(query.dtype), None

        stock, self.code.chunk_kimi_delta_attention = self.code.chunk_kimi_delta_attention, chunk
        try:
            yield
        finally:
            self.code.chunk_kimi_delta_attention = stock


def open_model(path: str | Path, layers: int | None = None, device: str = "cuda") -> Model:
    config = read_config(path)
    kind = config.get("model_type")
    if kind not in KDA_MODELS:
        raise ValueError(f"{path} is a {kind}, not one of {', '.join(KDA_MODELS)}")
    return (Kimi if kind in KIMI else Glm)(path, config, layers, device)


def load_tokenizer(path: str | Path, trust_remote_code: bool = False):
    from transformers import AutoTokenizer

    if read_config(path)["model_type"] in KIMI and not trust_remote_code:
        raise ValueError("Kimi's tokenizer is Python code in the model's repository: allow it with --trust-remote-code")
    return AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)


# --- What a state costs at every rank ------------------------------------------------------------------------------------


def suffix_sums(x: torch.Tensor) -> torch.Tensor:
    """What is left from every position on: `[..., n]` to `[..., n + 1]`, the last being 0."""
    return F.pad(x.flip(-1).cumsum(-1).flip(-1), (0, 1))


class Recorder:
    """A `Rule` that keeps the states after every `every` tokens and what the next token reads."""

    CHUNK = 16  # tokens at once; more would leave the range of the numbers

    def __init__(self, every: int):
        assert every % self.CHUNK == 0, f"states can be measured every {self.CHUNK}, {2 * self.CHUNK}, ... tokens"
        self.every = every

    def __call__(self, query, key, value, log_decay, beta):
        states = []

        def keep(tokens, state):
            if tokens % self.every == 0 and tokens < query.shape[-2]:
                states.append(state.detach().float())

        self.output = kda.run(query, key, value, log_decay, beta, chunk=self.CHUNK, after_chunk=keep)[0]
        self.states = torch.stack(states, dim=1)  # [heads, positions, value, key]
        self.after = slice(self.every, None, self.every)
        self.reader = (query.detach() * log_decay.detach().exp())[:, self.after].double()
        return self.output

    def costs(self, gradients: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        """The three costs of `lowrank_qwen.calibrate`, `[heads, 129]`, summed over the positions."""
        states = self.states.double()
        energy, directions = torch.linalg.eigh(states.mT @ states)
        energy, directions = energy.flip(-1).clamp_min(0), directions.flip(-1)
        read = (directions.mT @ self.reader[..., None])[..., 0]
        pull = torch.stack([g[:, self.after].double() for g in gradients])[
            ..., None
        ]  # [draws, heads, positions, value, 1]
        pull = ((states @ directions).mT @ pull)[..., 0]
        costs = {
            "energy": suffix_sums(energy) / energy.sum(-1, keepdim=True).clamp_min(1e-30),
            "readout": suffix_sums(energy * read.square()),
            "output": suffix_sums(pull * read).square().mean(0) / 2,
            "size": self.output.detach()[:, self.after].double().square().sum(-1),
        }
        return {name: cost.sum(1).cpu() for name, cost in costs.items()}


def _to_cpu(after: Carry, before: Carry, before_cpu: Carry) -> Carry:
    """`after` in main memory. Tensors that a layer only passed on are not copied again."""
    there = {id(x): y for x, y in zip(before, before_cpu, strict=True)}
    return tuple(there[id(x)] if id(x) in there else x.cpu() for x in after)


def measure(model: Model, texts: list[torch.Tensor], every: int, draws: int, seed: int = 0, say=print) -> list[dict]:
    """For each text the costs `[KDA layers, heads, 129]` summed over the measured positions, and their number (`count`)."""
    device, inputs, started = model.device, [[] for _ in texts], time.time()

    def done(way: str, layer: int):
        say(
            f"{way}: layer {layer + 1} of {model.layers} done after {(time.time() - started) / 60:.1f} minutes",
            flush=True,
        )

    with torch.no_grad():
        for carries, text in zip(inputs, texts, strict=True):
            carries.append(tuple(x.cpu() for x in model.embed(text.to(device))))
        one = sum(x.nbytes for carries in inputs for x in carries[0])
        needed = one * (
            model.layers + 1 + draws * (1 + model.layers // (getattr(model, "block", None) or model.layers + 1))
        )
        say(f"needs about {needed / 2**30:.0f} GiB of main memory; fewer or shorter texts need less", flush=True)
        for i in range(model.layers):
            layer = model.load(i)
            for carries in inputs:
                before = tuple(x.to(device) for x in carries[-1])
                carries.append(_to_cpu(layer(before, dense), before, carries[-1]))
            del layer
            done("forward", i)

    gradients = []  # for every text and draw: of the carry that the current layer returned
    for n, carries in enumerate(inputs):
        last = tuple(x.to(device).requires_grad_() for x in carries.pop())
        log_p = model.logits(last).float().log_softmax(-1)
        if not log_p.isfinite().all():
            raise ValueError("the model's output is not finite: is its checkpoint complete?")
        torch.manual_seed(1000 * seed + n)
        drawn = torch.multinomial(log_p.detach().exp(), draws, replacement=True)
        gradients.append([])
        for draw in range(draws):
            score = log_p.gather(-1, drawn[:, draw, None]).sum()
            gradients[n].append(tuple(x.cpu() for x in torch.autograd.grad(score, last, retain_graph=draw < draws - 1)))
        del last, log_p, score

    found: list[list[dict]] = [[] for _ in texts]
    for i in reversed(range(model.kda_layers[0], model.layers)):
        layer, has_states = model.load(i), i in model.kda_layers
        for n, carries in enumerate(inputs):
            before = tuple(x.to(device).requires_grad_() for x in carries.pop())
            recorder = Recorder(every) if has_states else None
            after = layer(before, recorder)
            of_outputs = []
            for draw in range(draws):
                wanted = [*before, recorder.output] if has_states else before
                coming = [x.to(device) for x in gradients[n][draw]]
                got = torch.autograd.grad(after, wanted, coming, retain_graph=draw < draws - 1)
                gradients[n][draw] = tuple(x.cpu() for x in got[: len(before)])
                of_outputs += got[len(before) :]
            if has_states:
                found[n].append(recorder.costs(of_outputs))
        del layer, before, after, recorder, coming, got, of_outputs
        done("backward", i)
    count = [len(range(every, len(text), every)) for text in texts]
    return [
        {name: torch.stack([costs[name] for costs in reversed(of_text)]) for name in of_text[0]} | {"count": positions}
        for of_text, positions in zip(found, count, strict=True)
    ]


# --- How far low-rank states move the output -------------------------------------------------------------------------------


@torch.no_grad()
def drift(
    model: Model, texts: list[torch.Tensor], rules: dict[str, Callable[..., torch.Tensor]]
) -> dict[str, torch.Tensor]:
    """KL divergence of the next-token distribution from the dense model's, `[texts]`, in nats per token, for every rule.

    A rule here also gets the number of the KDA layer first, as in `kda_reference`. All go through the layers side by side.
    """
    variants = {"": lambda layer, *tokens: dense(*tokens)} | rules
    device = model.device
    carries = {
        (name, n): tuple(x.cpu() for x in model.embed(t.to(device))) for name in variants for n, t in enumerate(texts)
    }
    for i in range(model.layers):
        layer, number = model.load(i), model.kda_layers.index(i) if i in model.kda_layers else None
        for (name, n), carry in carries.items():
            before = tuple(x.to(device) for x in carry)
            carries[name, n] = _to_cpu(layer(before, functools.partial(variants[name], number)), before, carry)
        del layer
    result = {name: torch.zeros(len(texts)) for name in rules}
    for n in range(len(texts)):
        log_p = {
            name: model.logits(tuple(x.to(device) for x in carries[name, n])).float().log_softmax(-1)
            for name in variants
        }
        for name in rules:
            result[name][n] = (log_p[""].exp() * (log_p[""] - log_p[name])).sum(-1).mean()
    return result
