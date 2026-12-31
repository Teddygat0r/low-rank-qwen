"""SGLang plug-in: published ways to shrink Gated DeltaNet recurrent states, in the same server as ours.

Start the server with `--disable-radix-cache` and

    SGLANG_EXTERNAL_MODEL_PACKAGE=lowrank_qwen.sglang_baselines
    LOWRANK_QWEN_BASELINE=<one of STORES>

`fastrebase` also needs LOWRANK_QWEN_SPECTRA, the file `record-spectra` wrote for the same model.
Every method runs through the same wiring (`lowrank_qwen.sglang_states`) as our own state
format, so what differs between two runs is the state format alone.
"""

from __future__ import annotations

import os

from lowrank_qwen import sglang_states
from lowrank_qwen.spectra import Spectra, calibrated_ranks

CONFIG_ENV, SPECTRA_ENV = "LOWRANK_QWEN_BASELINE", "LOWRANK_QWEN_SPECTRA"

# The stores are imported when used: LeapQuant's needs packages only its own environment has.


def _record_spectra(pool, config, layer_ids):
    from lowrank_qwen.sglang_baselines.spectra_recorder import SpectraRecorder

    return SpectraRecorder(pool, config.linear_num_key_heads, os.environ[SPECTRA_ENV])


def _sinkstate(pool, config, layer_ids):
    from lowrank_qwen.sglang_baselines.buffered import SinkStateStore

    return SinkStateStore(pool, config.linear_num_key_heads)


def _fastrebase(pool, config, layer_ids):
    from lowrank_qwen.sglang_baselines.buffered import FastRebaseStore

    ranks = calibrated_ranks(Spectra.load(os.environ[SPECTRA_ENV]))
    return FastRebaseStore(pool, config.linear_num_key_heads, ranks)


def _leapquant(pool, config, layer_ids):
    from lowrank_qwen.sglang_baselines.leapquant_store import LeapQuantStore

    return LeapQuantStore(pool, config.linear_num_key_heads)


def _leapquant_kda(pool, config, layer_ids):
    from sglang.srt.runtime_context import linear_attn_tp_size

    from lowrank_qwen.sglang_baselines.leapquant_store import LeapQuantKdaStore

    settings = config.linear_attn_config
    return LeapQuantKdaStore(pool, settings["num_heads"] // linear_attn_tp_size(), settings.get("gate_lower_bound"))


STORES = {
    "record-spectra": _record_spectra,
    "sinkstate": _sinkstate,
    "fastrebase": _fastrebase,
    "leapquant": _leapquant,
    "leapquant-kda": _leapquant_kda,  # for GLM-5.3-Flash and other models with Kimi Delta Attention
}

CONFIG = os.environ.get(CONFIG_ENV, "")
if CONFIG not in STORES:
    raise RuntimeError(f"{__name__} was loaded but {CONFIG_ENV}={CONFIG!r} is not one of {sorted(STORES)}")
if CONFIG == "leapquant-kda":
    from lowrank_qwen.sglang_kda.kernel import install

    install(CONFIG, STORES[CONFIG])
else:
    sglang_states.install(CONFIG, STORES[CONFIG])
