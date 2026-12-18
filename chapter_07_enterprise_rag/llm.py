"""Chat calls through chapter 5's client, with a running count of calls, tokens, and time."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "chapter_05_decoders_in_action"))
from llm_client import get_client  # noqa: E402

ROUTER_MODEL = "gpt-5.4-mini"
ANSWER_MODEL = "gpt-5.5"

# US$ per million tokens (input, output); check current prices before relying on them
PRICES = {"gpt-5.5": (5.00, 30.00), "gpt-5.4-mini": (0.75, 4.50),
          "gpt-5": (1.25, 10.00), "gpt-5-mini": (0.25, 2.00)}  # gpt-5 rates price the saved runs

_client = None
_lock = threading.Lock()


class Usage:
    def __init__(self):
        self.calls, self.input_tokens, self.output_tokens, self.cost = 0, 0, 0, 0.0

    def add(self, model, usage):
        price_in, price_out = PRICES.get(model, (0, 0))
        with _lock:
            self.calls += 1
            self.input_tokens += usage.prompt_tokens
            self.output_tokens += usage.completion_tokens
            self.cost += (usage.prompt_tokens * price_in + usage.completion_tokens * price_out) / 1e6

    def as_dict(self):
        return {"calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "cost": round(self.cost, 5)}


def chat(messages, model=ANSWER_MODEL, usage: Usage | None = None, max_tokens=8000) -> str:
    global _client
    _client = _client or get_client()
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    response = _client.chat.completions.create(
        model=model, messages=messages, max_completion_tokens=max_tokens)
    if usage is not None:
        usage.add(model, response.usage)
    return response.choices[0].message.content or ""


def timed(fn, *args, **kwargs):
    start = time.time()
    out = fn(*args, **kwargs)
    return out, time.time() - start
