"""Thin wrapper around the Mistral chat API, plus a scripted FakeLLM for offline tests.

Why a wrapper: the rest of the code depends on a 1-method interface (`chat`) returning a
plain `LLMResponse`, not on SDK classes. That keeps tests network-free, makes SDK upgrades
a one-file change, and lets us count model calls for the trace and the evals.
"""
from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import dataclass, field

from assistant import config


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


def _import_mistral():
    """The client moved between SDK major versions; support both layouts."""
    try:
        from mistralai import Mistral
    except ImportError:
        from mistralai.client import Mistral
    return Mistral


def _parse_arguments(raw) -> dict:
    """Tool arguments arrive as a JSON string (or dict); malformed JSON must not crash the loop."""
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _text(content) -> str:
    """Message content can be a string or a list of chunks depending on the model."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(getattr(chunk, "text", "") or "" for chunk in content)


def _is_rate_limited(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 429 or "429" in str(exc)


class MistralLLM:
    def __init__(self, api_key: str | None = None):
        key = api_key or os.getenv("MISTRAL_API_KEY")
        if not key:
            raise RuntimeError("MISTRAL_API_KEY is not set. Copy .env.example to .env and add your key.")
        self._client = _import_mistral()(api_key=key)
        self.calls = 0

    def chat(self, model: str, messages: list[dict], tools: list[dict] | None = None,
             json_mode: bool = False, temperature: float = 0.0) -> LLMResponse:
        kwargs = {"model": model, "messages": messages, "temperature": temperature}
        if tools:
            kwargs.update(tools=tools, tool_choice="auto")
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        for attempt in range(config.LLM_MAX_RETRIES):
            self.calls += 1
            try:
                response = self._client.chat.complete(**kwargs)
                break
            except Exception as exc:  # retry only rate limits; everything else surfaces
                if attempt == config.LLM_MAX_RETRIES - 1 or not _is_rate_limited(exc):
                    raise
                time.sleep(2 ** attempt)
        message = response.choices[0].message
        return LLMResponse(
            content=_text(message.content),
            tool_calls=[ToolCall(tc.id, tc.function.name, _parse_arguments(tc.function.arguments))
                        for tc in (message.tool_calls or [])],
        )


class FakeLLM:
    """Returns scripted responses in order and records every request for assertions.

    A script item can be a string (plain answer), an LLMResponse (e.g. a tool call) or an
    Exception (raised, to simulate an API failure).
    """

    def __init__(self, responses=()):
        self.responses = list(responses)
        self.requests: list[dict] = []
        self.calls = 0

    def chat(self, model, messages, tools=None, json_mode=False, temperature=0.0) -> LLMResponse:
        self.calls += 1
        self.requests.append({"model": model, "messages": copy.deepcopy(messages),
                              "tools": tools, "json_mode": json_mode})
        if not self.responses:
            raise AssertionError("FakeLLM ran out of scripted responses")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResponse(content=item) if isinstance(item, str) else item


def tool_call(name: str, call_id: str = "call_1", **arguments) -> LLMResponse:
    """Test helper: a model response that requests a single tool call."""
    return LLMResponse(tool_calls=[ToolCall(call_id, name, arguments)])
