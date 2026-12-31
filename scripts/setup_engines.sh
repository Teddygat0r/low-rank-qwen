#!/bin/bash
# Build .venv-vllm and .venv-trtllm, the other engines that slurm/env.sh can serve (configurations vllm* and trtllm*).
# Each gets an environment of its own: they pin different versions of torch, transformers and FlashInfer than SGLang.
# scripts/engines/ lists every package of the environments the numbers in our lab notes (linked in docs/results.md) come from.
set -euo pipefail
cd "$(dirname "$0")/.."
uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python --torch-backend=cu132 "vllm==0.35.0"

uv venv --python 3.12 .venv-trtllm
# apache-tvm-ffi: TensorRT-LLM 1.3.0 pins a version that was withdrawn from PyPI; uv takes it only when it is named.
# openmpi: the library TensorRT-LLM links against, which the cluster does not have.
uv pip install --python .venv-trtllm/bin/python --torch-backend=cu130 --prerelease=allow \
    --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match \
    "tensorrt-llm==1.3.0" "apache-tvm-ffi==0.1.13.post2" openmpi aiohttp
