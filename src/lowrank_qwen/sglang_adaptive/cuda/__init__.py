"""Kernels in plain CUDA for `DelayedStore`, used in place of the Triton ones.

`LOWRANK_QWEN_CUDA=decode,fold` turns them on: `decode.py` and `decode.cu` read the states and append a token,
`check.py` and `check.cu` append several guessed ones, `fold.py` writes the buffers back, with `fold.cu` and, for
rank 16, `fold16.cu`; KDA states in int8 have `fold_kda.cu`, and `fold_full.cu` for those of full size. With either of the
two, `first_cut.py` and `first_cut.cu` cut the full states after a prompt.
The layout of the pool is the same for both kinds.
"""

import os

ENABLED = frozenset(filter(None, os.environ.get("LOWRANK_QWEN_CUDA", "").split(",")))
assert ENABLED <= {"decode", "fold"}, ENABLED
