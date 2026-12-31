#!/bin/bash
# Download the published kernels that scripts/race_kernels.py runs into the folder $1 (about 400 MB), at the versions
# the numbers in our lab notes come from (docs/results.md links them; links and licences: published_kernels.md there). This is other people's code: read it first.
#   scripts/fetch_kernels.sh /path/to/kernels
set -euo pipefail
python=$(cd "$(dirname "$0")/.." && pwd)/.venv/bin/python
mkdir -p "$1/prs" "$1/only" "$1/vllm_files/main"
cd "$1"
export GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1 GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1

while read -r repository commit; do
    folder=${repository/\//_}
    [ -d "$folder" ] && continue
    git init -q "$folder"
    git -C "$folder" fetch -q --depth 1 "https://github.com/$repository" "$commit"
    git -C "$folder" -c core.hooksPath=/dev/null checkout -q FETCH_HEAD
done <<'LIST'
Baladhurgesh/kernel-forge 545a351787ebda9e1863d42683e413793e643d00
BranchingNLP/FlashGDN 7822b2be2b29ffe030e93f027546d714415f15fd
Dreamer-Toby/STEPQuant 44a0f659d38143f3b7a4faf9aa0082a43f60bdc6
Johnny-Liou/ReplaySSM 73a9592e9d8a2268620e8883a82f5cec7442ed36
KarnbirKhera/KarnbirKhera-MLSys2026-gdn_decode 0fd03944962cc428ac8aa4fd408831e6b71785d3
Noman654/hybrid-llm-serving 6720c5ab9246321f6629c75cadcde56b2c153aba
Weili-0234/gdn-decode-kernel-cutile-mlsys-26-fib 644840d791de72ee800f19bba3a74626d146bbe9
ccs1112/gated-delta-net-kernels edb7683c09c7d74f26205cf170200337733c3efb
danialhasan/inference-engineering 40f725e29fbaa536341891d8c2ed2a9a48c3bc77
inclusionAI/cuLA 396a604f57daaadea612d372f0485e56f40c8d8f
kingsleykimm/h100_gdn_cuda c6cb5417de922028572acf54220b117602259308
lightseekorg/tokenspeed b710bb66accfd4c09f22c5eb8092ea1bfbd3994b
maiaryan/group08-gdn-kernels 5c20f8c8e0a8e7da8040672abfb9173caf5efafc
romitjain/kachua-mlsys 34fac5f0b9c9aaab9044ab3bb8198ef4604d5527
samanamp/gated-delta-network-kernel e5e47c653633de90d5f4237a0be870569c482e0e
yahya010/gdn-decode-leaderboard bc4dc2d1043ae96d710c6b961f8735a44174986c
yahya010/gdn-decode-makora 53b69836d2d9514359146d7a06e7bd16a3330c46
zz774ever/fp8-replayssm-gdn-kernel 29fd1a34d8094407e74f0a2a0d48bbd0f2dc4539
LIST
ln -sfn ../Johnny-Liou_ReplaySSM/low_precision only/low_precision

# Pull requests that are not merged. They may have changed since 2026-12-25.
curl -sfL https://github.com/sgl-project/sglang/pull/54894.diff -o prs/sglang-54894.diff
curl -sfL https://github.com/vllm-project/vllm/pull/73541.diff -o prs/vllm-73541.diff

# Files of vLLM's main branch that release 0.35.0 does not have.
raw=https://raw.githubusercontent.com/vllm-project/vllm/0aa7fa1d45820c68f84311eff691df5ce99b8a7a
for file in csrc/gdn/fused_gdn_decode.h csrc/gdn/fused_gdn_decode_16bit_kernel.cu \
    vllm/third_party/flash_linear_attention/ops/fused_recurrent_replayssm.py; do
    curl -sfL --create-dirs "$raw/$file" -o "vllm_files/main/$file"
done
curl -sfL "$raw/vllm/model_executor/layers/mamba/ops/ssm_state_quantization.py" -o vllm_files/ssm_state_quantization.py

# TokenSpeed's own build of Triton. One of its C files does not compile here without the first line.
uv pip install --target tokenspeed_triton --no-deps --python-version 3.12 "tokenspeed-triton==3.9.10.post20261216"
sed -i '1i #define _GNU_SOURCE' tokenspeed_triton/tokenspeed_triton/backends/nvidia/driver.c

# The only one that has to be built: with GCC 14, CMake, and the PyTorch of our .venv.
cd kingsleykimm_h100_gdn_cuda
for part in "cutlass NVIDIA/cutlass 59b61c606fe7aa4d33e60d3e6352cbfde98361c3" \
    "fmt fmtlib/fmt e69e5f977d458f2650bb346dadf2ad30c5320281"; do
    read -r name repository commit <<<"$part"
    git init -q "third-party/$name"
    git -C "third-party/$name" fetch -q --depth 1 "https://github.com/$repository" "$commit"
    git -C "third-party/$name" -c core.hooksPath=/dev/null checkout -q FETCH_HEAD
done
ln -sfn ../../third-party/cutlass/include/{cutlass,cute} gdn_cuda/include/  # for its run-time compiler
ln -sfn /usr/local/cuda/include/cccl/{cub,cuda,nv,thrust} gdn_cuda/include/
sed -i 's/--expt-related-constexpr/--expt-relaxed-constexpr/' csrc/jit/compiler.hpp  # a misspelled option
sed -i 's/"STT_FUNC"/"FUNC"/; s/"STO_ENTRY"/" ENTRY "/' csrc/jit/runtime.hpp  # cuobjdump prints other words now
set +u
source /opt/rh/gcc-toolset-14/enable
export CUDA_VISIBLE_DEVICES=
cmake -S . -B build_race -DBUILD_TESTS=OFF -DPython3_EXECUTABLE="$python" -DPYTHON_EXECUTABLE="$python" \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CXX_FLAGS=-I/usr/local/cuda/include/cccl
cmake --build build_race -j 16
