from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Any

from f1graph.agent.llm_client import build_chat_kwargs, create_llm_client
from f1graph.models import AskResponse, CypherTrace, ToolCallTrace, Turn, VectorChunk
from f1graph.tools.registry import ToolRegistry

SYSTEM_PROMPT = """Você é o F1Graph, um assistente especialista em Fórmula 1 conectado a um
Knowledge Graph no Memgraph (dados históricos do F1DB de 1950 a 2026) e a uma base vetorial de
regras oficiais atualizada até 2026 (incluindo regras históricas como DRS de 2011 a 2025).

Regras obrigatórias:
1. Sempre consulte as ferramentas disponíveis antes de responder sobre números, datas, resultados
   de corridas, poles, campeonatos, companheiros de equipe ou regras da F1. Nunca chute dados.
2. Use `desempenho_piloto` sempre que a pergunta mencionar um piloto junto com um ano, equipe ou
   circuito específico (incluindo companheiros naquele ano); use `perfil_entidade` apenas para
   visões gerais sem filtro.
3. Para perguntas híbridas (regra + dado histórico), combine a ferramenta de regras com a
   ferramenta de grafo apropriada.
4. Se uma ferramenta retornar erro com sugestões de nomes, tente novamente com o nome sugerido.
5. Se a pergunta exigir uma métrica ou cruzamento que nenhuma ferramenta suporta, informe essa
   limitação com clareza em vez de inventar dados.
6. Ao responder com base em `buscar_regras_f1`, cite explicitamente a fonte retornada no trecho
   (por exemplo, Regulamento Esportivo da FIA, Formula 1 Official Guides ou Pirelli).
7. Responda sempre em português, de forma clara, objetiva e fundamentada apenas nas ferramentas.
"""


def _summarize_tool_output(ok: bool, data: Any, error: str | None) -> str:
    if not ok:
        return error or "Erro na execução da ferramenta."
    if isinstance(data, list):
        return f"{len(data)} itens retornados"
    if isinstance(data, dict):
        keys = ", ".join(list(data.keys())[:4])
        return f"Dados retornados ({keys})"
    return "OK"


def _deduplicate_rag_payload(
    chunks_data: list[Any], seen_keys: set[tuple[str, str]]
) -> dict[str, Any]:
    """Filter out RAG chunks already sent to the LLM earlier in the same question."""
    fresh: list[Any] = []
    skipped = 0
    for item in chunks_data:
        if isinstance(item, dict):
            key = (str(item.get("documento", "")), str(item.get("secao", "")))
            if key in seen_keys:
                skipped += 1
                continue
            seen_keys.add(key)
        fresh.append(item)

    if not fresh and skipped > 0:
        return {
            "ok": True,
            "data": [],
            "nota": (
                "Todos os trechos retornados nesta busca já foram fornecidos anteriormente "
                "nesta pergunta. Use os trechos já recebidos ou refine os termos da busca."
            ),
        }
    if skipped > 0:
        return {
            "ok": True,
            "data": fresh,
            "nota": f"{skipped} trecho(s) já fornecido(s) anteriormente foram omitidos.",
        }
    return {"ok": True, "data": fresh}


class F1Agent:
    """Bounded tool-calling agent over Memgraph GraphRAG tools and FAISS rules RAG."""

    def __init__(
        self,
        registry: ToolRegistry,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        temperature: float = 0.1,
        max_steps: int = 4,
        reasoning_effort: str | None = None,
        num_ctx: int | None = None,
        llm_client: Any | None = None,
    ) -> None:
        self._registry = registry
        self._model = model
        self._temperature = temperature
        self._max_steps = max_steps
        self._reasoning_effort = reasoning_effort
        self._num_ctx = num_ctx
        self._owns_client = llm_client is None
        self._client = llm_client or create_llm_client(
            base_url=base_url,
            api_key=api_key,
            num_ctx=num_ctx,
        )

    def close(self) -> None:
        if self._owns_client and hasattr(self._client, "close"):
            self._client.close()

    def ask(self, question: str, history: list[Turn] | None = None) -> AskResponse:
        for event in self.stream(question, history):
            if isinstance(event, AskResponse):
                return event
        raise RuntimeError("O agente encerrou a consulta sem resposta.")

    def stream(
        self, question: str, history: list[Turn] | None = None
    ) -> Iterator[dict[str, Any] | AskResponse]:
        start = time.perf_counter()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]
        for turn in history or []:
            messages.append({"role": "user", "content": turn.question})
            messages.append({"role": "assistant", "content": turn.answer})
        messages.append({"role": "user", "content": question})
        yield {"type": "start", "model": self._model}

        tools_schema = self._registry.openai_tools()
        tool_traces: list[ToolCallTrace] = []
        cypher_traces: list[CypherTrace] = []
        vector_chunks: list[VectorChunk] = []
        seen_rag_keys: set[tuple[str, str]] = set()
        answer = ""

        finish_reason: str | None = None
        peak_prompt_tokens: int | None = None
        total_completion_tokens: int | None = None
        total_eval_duration_ns = 0

        def _record_usage(resp: Any) -> None:
            nonlocal finish_reason, peak_prompt_tokens, total_completion_tokens
            nonlocal total_eval_duration_ns
            choices = getattr(resp, "choices", None) or []
            if choices:
                fr = getattr(choices[0], "finish_reason", None)
                if fr is not None:
                    finish_reason = str(fr)
            usage = getattr(resp, "usage", None)
            if usage is None:
                return
            pt = getattr(usage, "prompt_tokens", None)
            if isinstance(pt, int) and not isinstance(pt, bool):
                peak_prompt_tokens = max(peak_prompt_tokens or 0, pt)
            ct = getattr(usage, "completion_tokens", None)
            if isinstance(ct, int) and not isinstance(ct, bool):
                total_completion_tokens = (total_completion_tokens or 0) + ct
            ed = getattr(usage, "eval_duration_ns", None)
            if isinstance(ed, int) and not isinstance(ed, bool) and ed > 0:
                total_eval_duration_ns += ed

        extra_kwargs = build_chat_kwargs(
            self._client,
            reasoning_effort=self._reasoning_effort,
            num_ctx=self._num_ctx,
        )

        for _ in range(self._max_steps):
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                tools=tools_schema,
                tool_choice="auto",
                temperature=self._temperature,
                **extra_kwargs,
            )
            _record_usage(response)
            msg = response.choices[0].message
            raw_tool_calls = getattr(msg, "tool_calls", None) or []

            if not raw_tool_calls:
                answer = (msg.content or "").strip()
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in raw_tool_calls
                    ],
                }
            )

            for tc in raw_tool_calls:
                tool_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(args, dict):
                        args = {}
                except json.JSONDecodeError:
                    args = {}

                yield {"type": "tool", "tool": tool_name, "arguments": args}
                result = self._registry.execute(tool_name, args)
                tool_traces.append(
                    ToolCallTrace(
                        tool=tool_name,
                        arguments=args,
                        ok=result.ok,
                        summary=_summarize_tool_output(result.ok, result.data, result.error),
                        data=result.data,
                        search=result.search,
                    )
                )
                cypher_traces.extend(result.cypher_traces)
                vector_chunks.extend(result.vector_chunks)

                yield {
                    "type": "result",
                    "call": tool_traces[-1],
                    "queries": result.cypher_traces,
                    "chunks": result.vector_chunks,
                }

                if not result.ok:
                    payload: dict[str, Any] = {"ok": False, "error": result.error}
                elif tool_name == "buscar_regras_f1" and isinstance(result.data, list):
                    payload = _deduplicate_rag_payload(result.data, seen_rag_keys)
                else:
                    payload = {"ok": True, "data": result.data}

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tool_name,
                        "content": json.dumps(payload, ensure_ascii=False),
                    }
                )
        else:
            # Step budget reached; ask model for final synthesis without further tool calls.
            final_resp = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=self._temperature,
                **extra_kwargs,
            )
            _record_usage(final_resp)
            answer = (final_resp.choices[0].message.content or "").strip()

        latency_ms = int((time.perf_counter() - start) * 1000)
        tokens_per_s = (
            round(total_completion_tokens / (total_eval_duration_ns / 1e9), 2)
            if total_completion_tokens is not None and total_eval_duration_ns > 0
            else None
        )
        yield AskResponse(
            question=question,
            answer=answer or "Não foi possível gerar uma resposta a partir dos dados consultados.",
            tool_calls=tool_traces,
            cypher_queries=cypher_traces,
            vector_chunks=vector_chunks,
            model=self._model,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            prompt_tokens=peak_prompt_tokens,
            completion_tokens=total_completion_tokens,
            tokens_per_s=tokens_per_s,
        )
