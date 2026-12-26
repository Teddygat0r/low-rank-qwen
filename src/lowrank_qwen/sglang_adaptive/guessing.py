"""Low-rank states with a buffer (`delayed.py`) that can take back tokens, for speculative decoding.

The server guesses a few tokens ahead, runs the model on all of them at once (a *check*), and keeps the first ones it
agrees with. So a check has to give the output of `tokens` tokens per request, and then forget those that were wrong.

* `check` reads every state once, for all tokens, and writes one row per token into the buffer.
* Every slot has its own fill level `filled`. Only the rows below it count. `accept` moves it on by the accepted tokens;
  the rows of wrong guesses stay above it, are never read, and the next check overwrites them.
* `before_check` writes all buffers of the batch back when one of them might not have room for another check. With
  4 tokens per check and 8 rows that is every second check, after about 6 accepted tokens. Every write-back costs
  accuracy, so this is worse than 8 tokens without guessing. 12 rows (`-w12`) give every third check, about 9 tokens.

How many tokens were accepted is only known on the GPU, and waiting for it would cost time. So `before_check` counts on
the CPU the most rows that each request can have, and a request it does not know may have a full buffer. If a buffer had
no room in spite of that, `check` would leave it alone and count the case. `accept` counts its calls on the GPU, as
SGLang can record it in a CUDA graph. A write-back sends both counts to the CPU, and a later one raises an error if they
are wrong.

The kernel below takes float32 and bfloat16 and any rank. With `LOWRANK_QWEN_CUDA=decode,fold` the kernels in `cuda/`
take bfloat16 and int8; int8 needs them. See docs/spec-dec.md.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from lowrank_qwen import uneven
from lowrank_qwen.sglang_adaptive import cuda
from lowrank_qwen.sglang_adaptive.delayed import APPEND_WARPS, CHUNK, EMPTY, DelayedStore
from lowrank_qwen.sglang_adaptive.kernels import DENSE_ROWS
from lowrank_qwen.sglang_baselines.kernels import _matmul


@triton.jit
def _load_unit_rows(p_first, o_t, o_k, stride):
    """Rows `[tokens, K]`, `stride` numbers apart, each scaled to unit length."""
    x = tl.load(p_first + o_t[:, None] * stride + o_k[None, :]).to(tl.float32)
    return x / tl.sqrt(tl.sum(x * x, axis=1) + 1e-6)[:, None]


@triton.jit
def _through_rows(x, right, left):
    """`x` `[tokens, K]` times the sum of `right_r left_r^T` over a few rows `r`, too few for `tl.dot` to sum over."""
    return tl.sum(_matmul(x, tl.trans(right))[:, :, None] * left[None, :, :], axis=1)


@triton.jit
def _check_kernel(
    mixed,
    a,
    b,
    A_log,
    dt_bias,
    out,
    pool,
    totals,
    slots,
    filled_rows,
    overflows,
    heads,
    first_rows,
    ranks,
    scale,
    slot_rows,
    buffer_row,
    MEMBERS: tl.constexpr,
    KEY_HEADS: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    PERIOD: tl.constexpr,
    TOKENS: tl.constexpr,
    DENSE: tl.constexpr,
    ROWS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """`TOKENS` tokens of one state, or of `ROWS` of its `V` value rows.

    The state before the check is multiplied with all queries and keys at once. A token `s` turns the state `S` into
    `decay_s S + write_s key_s^T`, so it changes the products of the tokens after it by way of the overlaps
    `key_s . query_t` and `key_s . key_t` alone.
    """
    i_state, i_rows = tl.program_id(0) // (V // ROWS), tl.program_id(0) % (V // ROWS)
    i_request, i_member = i_state // MEMBERS, i_state % MEMBERS
    i_head = tl.load(heads + i_member)
    o_k, o_v, o_c, o_t = tl.arange(0, K), i_rows * ROWS + tl.arange(0, ROWS), tl.arange(0, CHUNK), tl.arange(0, TOKENS)
    i_token = i_request * TOKENS  # the first of this request
    p_out = out + ((i_token + o_t) * HEADS + i_head)[:, None] * V + o_v[None, :]
    slot = tl.load(slots + i_request).to(tl.int64)
    filled = PERIOD
    if slot >= 0:
        filled = tl.load(filled_rows + slot)
        if filled + TOKENS > PERIOD:
            tl.atomic_add(overflows, 1)
    if filled + TOKENS > PERIOD:  # padding, or no room
        tl.store(p_out, tl.zeros([TOKENS, ROWS], dtype=out.dtype.element_ty))
    else:
        i_key_head, numbers = i_head // (HEADS // KEY_HEADS), 2 * KEY_HEADS * K + HEADS * V
        p_token = mixed + i_token * numbers  # [queries of all key heads | keys | values of all heads]
        query = _load_unit_rows(p_token + i_key_head * K, o_t, o_k, numbers) * scale
        key = _load_unit_rows(p_token + (KEY_HEADS + i_key_head) * K, o_t, o_k, numbers)
        p_value = p_token + 2 * KEY_HEADS * K + i_head * V
        value = tl.load(p_value + o_t[:, None] * numbers + o_v[None, :]).to(tl.float32)
        gate = (i_token + o_t) * HEADS + i_head
        x = tl.load(a + gate).to(tl.float32) + tl.load(dt_bias + i_head).to(tl.float32)
        softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        decays = tl.exp(-tl.exp(tl.load(A_log + i_head).to(tl.float32)) * softplus)
        betas = 1.0 / (1.0 + tl.exp(-tl.load(b + gate).to(tl.float32)))

        # Rows from `filled` on are no tokens yet, whatever they hold: wrong guesses, or what another program of this
        # state has just stored.
        p_totals, o_n = totals + (slot * HEADS + i_head) * PERIOD, tl.arange(0, 16 if PERIOD == 12 else PERIOD)
        total = tl.load(p_totals + o_n, mask=o_n < filled, other=0.0)
        before = tl.minimum(tl.min(total, axis=0), 0.0)  # totals only fall

        # The state before the check times the queries and the keys, `[tokens, rows]`.
        first_row = tl.load(first_rows + i_member) + slot * slot_rows
        if DENSE:
            stored = tl.load(pool + first_row * (V + K) + o_v[:, None] * K + o_k[None, :]).to(tl.float32)
            at_query, at_key = _matmul(query, tl.trans(stored)), _matmul(key, tl.trans(stored))
        else:
            at_query, at_key = tl.zeros([TOKENS, ROWS], dtype=tl.float32), tl.zeros([TOKENS, ROWS], dtype=tl.float32)
            for start in range(0, tl.load(ranks + i_member), CHUNK):
                p_rows = pool + (first_row + start + o_c)[:, None] * (V + K)
                right = tl.load(p_rows + V + o_k[None, :]).to(tl.float32)
                left = tl.load(p_rows + o_v[None, :]).to(tl.float32)
                at_query += _through_rows(query, right, left)
                at_key += _through_rows(key, right, left)
        at_query *= tl.exp(before)
        at_key *= tl.exp(before)
        first_token = buffer_row + slot * slot_rows + i_head * PERIOD
        for start in range(0, filled, CHUNK):
            is_token = start + o_c < filled
            weight = tl.exp(before - tl.load(p_totals + start + o_c, mask=is_token, other=float("inf")))
            p_rows = pool + (first_token + start + o_c)[:, None] * (V + K)
            right = tl.load(p_rows + V + o_k[None, :], mask=is_token[:, None], other=0.0).to(tl.float32)
            left = tl.load(p_rows + o_v[None, :], mask=is_token[:, None], other=0.0).to(tl.float32) * weight[:, None]
            at_query += _through_rows(query, right, left)
            at_key += _through_rows(key, right, left)

        # The delta rule S <- decay S + write key^T, with write = beta (value - decay S key), token by token.
        key_query, key_key = _matmul(key, tl.trans(query)), _matmul(key, tl.trans(key))
        writes, new_totals = tl.zeros([TOKENS, ROWS], dtype=tl.float32), tl.zeros([TOKENS], dtype=tl.float32)
        for t in range(TOKENS):
            is_t, from_t = (o_t == t)[:, None], (o_t >= t)[:, None]
            decay = tl.sum(tl.where(o_t == t, decays, 0.0), axis=0)
            beta = tl.sum(tl.where(o_t == t, betas, 0.0), axis=0)
            at_query = tl.where(from_t, decay * at_query, at_query)
            at_key = tl.where(from_t, decay * at_key, at_key)
            write = beta * tl.sum(tl.where(is_t, value - at_key, 0.0), axis=0)
            with_query = tl.sum(tl.where(is_t, key_query, 0.0), axis=0)  # of this key
            with_key = tl.sum(tl.where(is_t, key_key, 0.0), axis=0)
            at_query += tl.where(from_t, with_query[:, None] * write[None, :], 0.0)
            at_key += tl.where(from_t, with_key[:, None] * write[None, :], 0.0)
            writes = tl.where(is_t, write[None, :], writes)
            before += tl.log(tl.maximum(decay, 1e-30))
            new_totals = tl.where(o_t == t, before, new_totals)

        tl.store(p_out, at_query.to(out.dtype.element_ty))
        p_rows = pool + (first_token + filled + o_t)[:, None] * (V + K)
        tl.store(p_rows + o_v[None, :], writes.to(pool.dtype.element_ty))
        if i_rows == 0:
            tl.store(p_rows + V + o_k[None, :], key.to(pool.dtype.element_ty))
            tl.store(p_totals + filled + o_t, new_totals)


class GuessingStore(DelayedStore):
    """A `DelayedStore` whose requests take `tokens` tokens per step and keep only some of them.

    For every step of the server: `before_check`, `check` for each layer, `accept`.
    """

    def __init__(self, *args, tokens: int, **kwargs):
        super().__init__(*args, **kwargs)
        assert tokens in (2, 4, 8) and tokens <= self.period, tokens
        self.tokens = tokens
        self.cuda = None  # the kernels in plain CUDA, if they are turned on and can read these states
        if "decode" in cuda.ENABLED:
            from lowrank_qwen.sglang_adaptive.cuda import check

            self.cuda = check if check.can_read(self) else None
        assert self.cuda or not self.int8, "guessing on int8 states needs LOWRANK_QWEN_CUDA=decode"
        slots, device = self.pool.shape[1], self.pool.device
        self.filled = torch.zeros(slots, dtype=torch.int32, device=device)  # also read inside CUDA graphs
        self.counts = torch.zeros(2, dtype=torch.int32, device=device)  # checks without room (of a state), answers
        self.counts_seen = torch.zeros(2, dtype=torch.int32, pin_memory=True)
        self.seen, self.checks_then = torch.cuda.Event(), 0  # when `counts_seen` is complete; the checks up to then
        self.checks = 0
        self.most_rows: dict[str, int] = {}  # by request: `filled` is at most this

    def reset(self, slots):
        super().reset(slots)
        self.filled[slots.long()] = 0

    def compress(self, layers, slots, dense):
        super().compress(layers, slots, dense)
        self.filled[slots.long()] = 0

    def after_prompt(self, requests):
        self.most_rows.update(dict.fromkeys(requests, 0))

    def before_check(self, requests, slots):
        rows = [self.most_rows.get(request, self.period) for request in requests]
        if max(rows) + self.tokens > self.period:
            self.fold(slots())
            rows = [0] * len(rows)
        self.most_rows.update(zip(requests, (row + self.tokens for row in rows)))
        self.checks += 1
        if len(self.most_rows) > 4 * len(self.filled):  # most of them have ended; one that has not is then unknown
            self.most_rows = {request: self.most_rows[request] for request in requests}

    def check(self, layer, mixed, a, b, A_log, dt_bias, slots, out):
        requests, heads, value_dim = len(slots), self.heads, self.value_dim
        assert out.shape == (requests * self.tokens, heads, value_dim), (out.shape, requests)
        assert mixed.shape == (len(out), 2 * self.key_heads * self.key_dim + heads * value_dim)
        assert a.shape == b.shape == out.shape[:2] and all(x.is_contiguous() for x in (mixed, a, b))
        groups = self.append_groups[layer]
        if self.cuda:
            groups = self.cuda.check(self, layer, mixed, a, b, A_log, dt_bias, slots, out)
            assert not (groups and self.int8), groups
        for dense, members, first_rows, ranks in groups:
            rows = DENSE_ROWS if dense else value_dim
            _check_kernel[(requests * len(members) * (value_dim // rows),)](
                *(mixed, a, b, A_log, dt_bias, out, self.pool, self.totals[layer], slots, self.filled, self.counts),
                *(members, first_rows, ranks, self.key_dim**-0.5, self.slot_rows, self.layer_buffers[layer]),
                MEMBERS=len(members),
                KEY_HEADS=self.key_heads,
                HEADS=heads,
                K=self.key_dim,
                V=value_dim,
                PERIOD=self.period,
                TOKENS=self.tokens,
                DENSE=dense,
                ROWS=rows,
                CHUNK=CHUNK,
                num_warps=APPEND_WARPS,
            )

    def accept(self, slots, last):
        if self.cuda:
            self.cuda.accept(self, slots, last)
        else:
            self.filled.index_add_(0, slots.long(), last.int() + 1)
            self.counts[1] += 1

    def decode(self, *args):
        raise NotImplementedError("with guessing, every step of the server is a check")

    def _forget_guesses(self, slots):
        """Mark the rows that do not count as empty, for code that does not know `filled`."""
        beyond = torch.arange(self.period, device=self.filled.device) >= self.filled[slots.long()][:, None]
        self.totals[:, slots.long()] = self.totals[:, slots.long()].masked_fill(beyond[:, None], EMPTY)

    def expand(self, layers, slots):
        """Not between `check` and `accept`: it would lose the tokens in between."""
        self._forget_guesses(slots)
        return super().expand(layers, slots)

    def fold(self, slots):
        if self.seen.query():  # otherwise the CPU is far ahead of the GPU, and looks next time
            no_room, answers = self.counts_seen.tolist()
            if no_room:
                raise RuntimeError("a buffer had no room for the guessed tokens")
            if answers != self.checks_then:  # SGLang has changed
                raise RuntimeError(f"{self.checks_then} checks, but only {answers} times the accepted tokens")
            self.counts_seen.copy_(self.counts, non_blocking=True)
            self.seen.record()
            self.checks_then = self.checks
        self.write_back(slots)

    def write_back(self, slots):
        """Afterwards the buffers count as empty. Nobody reads `totals` from `filled` on, so it needs no reset."""
        if self.cuda:
            self.cuda.close(self, slots)
        else:
            self._forget_guesses(slots)
            self.filled[slots.long()] = 0
        super().write_back(slots)
