#!/bin/bash
# Build .venv-leapquant: this project's locked environment plus LeapQuant's own kernels, which the
# `leapquant` baseline runs. It is separate because TileLang, which the kernels are written in,
# needs an older version of a package SGLang uses. LeapQuant is installed without its
# dependencies: it is made for vLLM, and only its kernels and state layout are used here.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_PROJECT_ENVIRONMENT=.venv-leapquant
uv sync --frozen
uv pip install --python .venv-leapquant "tilelang==0.1.12"
uv pip install --python .venv-leapquant --no-deps "git+https://github.com/leapquant/LeapQuant@cd137e74928ce7284aef087233a390360d3ff073"
