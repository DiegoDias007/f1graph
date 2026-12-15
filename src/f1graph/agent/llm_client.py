from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx
from openai import OpenAI


@dataclass(frozen=True)
class ToolCallFunction:
    name: str
    arguments: str


@dataclass(frozen=True)
class ToolCall:
    id: str
    function: ToolCallFunction
    type: str = "function"


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str
    tool_calls: list[ToolCall] | None = None


@dataclass(frozen=True)
class ChatChoice:
    index: int
    message: ChatMessage
    finish_reason: str | None = None


@dataclass(frozen=True)
class ChatUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    eval_duration_ns: int | None = None


@dataclass(frozen=True)
class ChatCompletionResponse:
    model: str
    choices: list[ChatChoice]
    usage: ChatUsage | None = None


def is_ollama_base_url(base_url: str, api_key: str = "") -> bool:
    """Return True when base_url targets a local or remote Ollama server."""
    parsed = urlparse(base_url.strip())
    host = (parsed.hostname or "").lower()
    if parsed.port == 11434:
        return True
    if "ollama" in host:
        return True
    if api_key.strip().lower() == "ollama" and host in {"localhost", "127.0.0.1", "::1"}:
        return True
    return False


def _ollama_chat_url(base_url: str) -> str:
    clean = base_url.strip().rstrip("/")
    for suffix in ("/api/chat", "/api", "/v1"):
        if clean.endswith(suffix):
            clean = clean[: -len(suffix)]
            break
    return f"{clean}/api/chat"


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "")
        content = msg.get("content")
        text = "" if content is None else str(content)

        if role == "tool":
            item: dict[str, Any] = {"role": "tool", "content": text}
            tool_name = msg.get("tool_name") or msg.get("name")
            if tool_name:
                item["tool_name"] = str(tool_name)
            converted.append(item)
            continue

        if role == "assistant" and msg.get("tool_calls"):
            ollama_calls: list[dict[str, Any]] = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                ollama_calls.append(
                    {
                        "function": {
                            "name": str(fn.get("name") or ""),
                            "arguments": _parse_tool_arguments(fn.get("arguments")),
                        }
                    }
                )
            converted.append({"role": "assistant", "content": text, "tool_calls": ollama_calls})
            continue

        converted.append({"role": role, "content": text})
    return converted


def _map_done_reason(done_reason: Any) -> str | None:
    if not isinstance(done_reason, str) or not done_reason:
        return None
    if done_reason == "length":
        return "length"
    if done_reason == "stop":
        return "stop"
    return done_reason


def _from_ollama_response(data: dict[str, Any], fallback_model: str) -> ChatCompletionResponse:
    if "error" in data and data["error"]:
        raise RuntimeError(f"Ollama /api/chat error: {data['error']}")

    raw_msg = data.get("message") or {}
    raw_calls = raw_msg.get("tool_calls") or []
    tool_calls: list[ToolCall] = []
    for idx, tc in enumerate(raw_calls):
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            args_str = raw_args
        else:
            args_str = json.dumps(raw_args or {}, ensure_ascii=False)
        tc_id = tc.get("id") or f"call_{idx + 1}"
        tool_calls.append(
            ToolCall(
                id=str(tc_id),
                function=ToolCallFunction(name=str(fn.get("name") or ""), arguments=args_str),
            )
        )

    message = ChatMessage(
        role=str(raw_msg.get("role") or "assistant"),
        content=str(raw_msg.get("content") or ""),
        tool_calls=tool_calls or None,
    )
    choice = ChatChoice(
        index=0,
        message=message,
        finish_reason=_map_done_reason(data.get("done_reason")),
    )

    prompt_tokens = data.get("prompt_eval_count")
    completion_tokens = data.get("eval_count")
    eval_duration_ns = data.get("eval_duration")
    usage: ChatUsage | None = None
    if any(v is not None for v in (prompt_tokens, completion_tokens, eval_duration_ns)):
        pt = int(prompt_tokens) if isinstance(prompt_tokens, int) else None
        ct = int(completion_tokens) if isinstance(completion_tokens, int) else None
        ed = int(eval_duration_ns) if isinstance(eval_duration_ns, int) else None
        total = (pt + ct) if (pt is not None and ct is not None) else None
        usage = ChatUsage(
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=total,
            eval_duration_ns=ed,
        )

    return ChatCompletionResponse(
        model=str(data.get("model") or fallback_model),
        choices=[choice],
        usage=usage,
    )


class _OllamaCompletions:
    def __init__(
        self,
        chat_url: str,
        http_client: httpx.Client,
        default_num_ctx: int | None = None,
    ) -> None:
        self._chat_url = chat_url
        self._http = http_client
        self._default_num_ctx = default_num_ctx

    def create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        reasoning_effort: str | None = None,
        num_ctx: int | None = None,
    ) -> ChatCompletionResponse:
        del tool_choice  # Ollama /api/chat activates tool calling when tools are supplied.

        options: dict[str, Any] = {}
        if temperature is not None:
            options["temperature"] = temperature
        effective_num_ctx = num_ctx if num_ctx is not None else self._default_num_ctx
        if effective_num_ctx is not None:
            options["num_ctx"] = effective_num_ctx
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        payload: dict[str, Any] = {
            "model": model,
            "messages": _to_ollama_messages(messages),
            "stream": False,
        }
        if options:
            payload["options"] = options
        if tools:
            payload["tools"] = tools
        if reasoning_effort is not None:
            payload["think"] = False if reasoning_effort == "none" else True

        response = self._http.post(self._chat_url, json=payload)
        response.raise_for_status()
        return _from_ollama_response(response.json(), fallback_model=model)


class _OllamaChatNamespace:
    def __init__(self, completions: _OllamaCompletions) -> None:
        self.completions = completions


class OllamaChatClient:
    """OpenAI-compatible chat completions adapter backed by Ollama's native /api/chat."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        timeout: float = 120.0,
        num_ctx: int | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._owns_http = http_client is None
        self._http = http_client or httpx.Client(timeout=timeout)
        self.chat_url = _ollama_chat_url(base_url)
        self.chat = _OllamaChatNamespace(
            _OllamaCompletions(
                chat_url=self.chat_url,
                http_client=self._http,
                default_num_ctx=num_ctx,
            )
        )

    def close(self) -> None:
        if self._owns_http:
            self._http.close()


def create_llm_client(
    *,
    base_url: str = "http://localhost:11434/v1",
    api_key: str = "ollama",
    timeout: float = 120.0,
    num_ctx: int | None = None,
) -> OllamaChatClient | OpenAI:
    """Return OllamaChatClient for Ollama endpoints and OpenAI for standard APIs."""
    if is_ollama_base_url(base_url, api_key):
        return OllamaChatClient(base_url=base_url, timeout=timeout, num_ctx=num_ctx)
    return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)


def build_chat_kwargs(
    client: Any,
    *,
    reasoning_effort: str | None = None,
    num_ctx: int | None = None,
) -> dict[str, Any]:
    """Build client-safe optional kwargs for chat.completions.create."""
    kwargs: dict[str, Any] = {}
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    if num_ctx is not None and isinstance(client, OllamaChatClient):
        kwargs["num_ctx"] = num_ctx
    return kwargs
