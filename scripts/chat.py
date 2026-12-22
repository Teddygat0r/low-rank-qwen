"""Long multi-turn chats against a running SGLang server: does the recurrent state hold up?

    python scripts/chat.py --port 30000 --label adaptive-r8-rotate --modes carry resend

Each chat opens with a list of locker codes and then alternates between a GSM8K problem and a
question about one of the codes (`lowrank_qwen.data.memory_chats`). All chats run at the same
time; within a chat the model sees its own earlier replies. Decoding is greedy.

There are two ways to serve a chat:
  * `resend`: every turn sends the whole conversation and the server reads it again from the
    start. This is what a stateless API without a prefix cache does. The recurrent state is
    rebuilt from a dense one at every turn, so compression errors cannot add up across turns.
  * `carry`: the server keeps the state between turns (an SGLang streaming session) and reads
    only the new message. A compressed state then has to carry the conversation, and errors
    can add up.

`carry` needs the server flags set in `slurm/chat.sbatch`. Results land in
`<out-dir>/chat-<facts>facts/<label>-<mode>.json`.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer

from lowrank_qwen.data import ChatTurn, memory_chats
from lowrank_qwen.hf_reference import MODEL_NAME

END_OF_MESSAGE = "<|im_end|>"


class Conversation:
    """One chat with the server, tracked as the exact token ids the model has seen."""

    def __init__(self, http: aiohttp.ClientSession, url: str, tokenizer, session_id: str | None):
        self.http, self.url, self.tokenizer = http, url, tokenizer
        self.session_id = session_id
        """The server-side session that carries the state, or None to resend everything."""
        self.end = tokenizer.convert_tokens_to_ids(END_OF_MESSAGE)
        self.tokens: list[int] = []

    async def _post(self, path: str, request: dict):
        async with self.http.post(f"{self.url}/{path}", json=request) as response:
            response.raise_for_status()
            return await response.json()

    async def open(self) -> None:
        if self.session_id is not None:
            await self._post(
                "open_session", {"capacity_of_str_len": 1 << 20, "session_id": self.session_id, "streaming": True}
            )

    async def say(self, message: str, max_tokens: int) -> tuple[str, str]:
        """Send a user message; returns the reply and why it ended (`stop` or `length`)."""
        text = f"<|im_start|>user\n{message}{END_OF_MESSAGE}\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        if self.tokens:
            text = "\n" + text
        new = self.tokenizer(text, add_special_tokens=False).input_ids
        if self.tokens and self.tokens[-1] != self.end:  # the last reply was cut off
            new = [self.end, *new]
        seen = len(self.tokens)
        self.tokens += new

        request = {"sampling_params": {"temperature": 0, "max_new_tokens": max_tokens}}
        if self.session_id is None:
            request["input_ids"] = self.tokens
        else:
            request |= {"input_ids": new, "session_params": {"id": self.session_id}}
        body = await self._post("generate", request)

        # The server must agree on the conversation, and must have re-read exactly what the mode
        # says: everything, or only the new message and the last token of its previous reply.
        info = body["meta_info"]
        expected_cached = 0 if self.session_id is None else max(seen - 1, 0)
        if (info["prompt_tokens"], info["cached_tokens"]) != (len(self.tokens), expected_cached):
            raise RuntimeError(f"expected {len(self.tokens)} tokens, {expected_cached} of them cached; got {info}")
        self.tokens += body["output_ids"]
        return body["text"], info["finish_reason"]["type"]


async def play(conversation: Conversation, turns: list[ChatTurn]) -> list[dict]:
    await conversation.open()
    records = []
    for position, turn in enumerate(turns):
        reply, finish_reason = await conversation.say(turn.prompt, turn.max_tokens)
        records.append(
            {
                "kind": turn.kind,
                "round": (position + 1) // 2,  # 0 is the opening message
                "correct": turn.grade(reply),
                "answer": turn.answer,
                "reply": reply,
                "finish_reason": finish_reason,
                "context_tokens": len(conversation.tokens),
            }
        )
    return records


async def run(url: str, tokenizer, chats: list[list[ChatTurn]], mode: str) -> list[list[dict]]:
    # A new connection per request: the server closes idle ones after a few seconds, and reusing
    # one at that moment loses the request. Retrying is no option, a session would hear it twice.
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=None)) as http:
        started = time.time_ns()
        sessions = [f"chat-{started}-{i}" if mode == "carry" else None for i in range(len(chats))]
        return await asyncio.gather(
            *(play(Conversation(http, url, tokenizer, session), turns) for session, turns in zip(sessions, chats))
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--label", required=True, help="name of the served configuration")
    parser.add_argument("--modes", nargs="+", choices=["carry", "resend"], default=["carry", "resend"])
    parser.add_argument("--chats", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=24, help="one GSM8K problem and one code question each")
    parser.add_argument("--facts", type=int, default=32, help="locker codes in the opening message")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    chats = memory_chats(args.chats, args.rounds, args.facts)
    for mode in args.modes:
        started = time.time()
        records = asyncio.run(run(f"http://127.0.0.1:{args.port}", tokenizer, chats, mode))
        result = {"label": args.label, "mode": mode, "facts": args.facts, "rounds": args.rounds, "chats": records}
        path = args.out_dir / f"chat-{args.facts}facts" / f"{args.label}-{mode}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1))
        turns = [turn for chat in records for turn in chat]
        scores = {
            kind: sum(t["correct"] for t in turns if t["kind"] == kind) / (args.chats * args.rounds)
            for kind in ("math", "recall")
        }
        length = sum(chat[-1]["context_tokens"] for chat in records) / len(records)
        print(
            f"{args.label} [{mode}, {args.facts} facts]: math {scores['math']:.1%}, recall {scores['recall']:.1%}, "
            f"{length:.0f} tokens per chat, {time.time() - started:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
