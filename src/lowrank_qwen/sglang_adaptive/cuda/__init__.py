"""Kernels in plain CUDA for `DelayedStore`, used in place of the Triton ones.

`LOWRANK_QWEN_CUDA=decode,fold` turns them on: `decode.py` and `decode.cu` read the states and append a token,
`fold.py` and `fold.cu` write the buffers back. The layout of the pool is the same for both kinds.
"""

import os

ENABLED = frozenset(filter(None, os.environ.get("LOWRANK_QWEN_CUDA", "").split(",")))
assert ENABLED <= {"decode", "fold"}, ENABLED
