"""Run the F1Graph vs Baseline benchmark across local Ollama models."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.scorer import (  # noqa: E402
    BenchmarkCase,
    build_blinded_judge_pack,
    load_dataset,
    render_markdown_report,
    score_run,
)
from f1graph.agent.llm_client import build_chat_kwargs, create_llm_client  # noqa: E402
from f1graph.agent.orchestrator import F1Agent  # noqa: E402
from f1graph.api.app import build_container  # noqa: E402
from f1graph.config import get_settings  # noqa: E402

DEFAULT_MODELS = ["qwen3.5:4b", "qwen3.5:9b", "gemma4:12b"]

BASELINE_SYSTEM_PROMPT = (
    "Você é um assistente especialista em Fórmula 1. "
    "Responda em português de forma clara, objetiva e direta. "
    "Se não souber um dado exato, diga explicitamente que não tem essa informação em vez de chutar."
)


def _warmup_model(
    client: Any, model: str, reasoning_effort: str | None, num_ctx: int | None
) -> None:
    """Load model weights into Ollama memory before timing benchmark runs."""
    extra = build_chat_kwargs(client, reasoning_effort=reasoning_effort, num_ctx=num_ctx)
    client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Responda apenas OK."}],
        temperature=0.0,
        max_tokens=8,
        **extra,
    )


def _extract_response_diagnostics(
    resp: Any,
) -> tuple[str | None, int | None, int | None, float | None]:
    choices = getattr(resp, "choices", None) or []
    finish_reason = getattr(choices[0], "finish_reason", None) if choices else None
    usage = getattr(resp, "usage", None)
    if usage is None:
        return finish_reason, None, None, None
    pt = getattr(usage, "prompt_tokens", None)
    ct = getattr(usage, "completion_tokens", None)
    ed = getattr(usage, "eval_duration_ns", None)
    prompt_tokens = pt if isinstance(pt, int) and not isinstance(pt, bool) else None
    completion_tokens = ct if isinstance(ct, int) and not isinstance(ct, bool) else None
    tokens_per_s = (
        round(completion_tokens / (ed / 1e9), 2)
        if completion_tokens is not None
        and isinstance(ed, int)
        and not isinstance(ed, bool)
        and ed > 0
        else None
    )
    return finish_reason, prompt_tokens, completion_tokens, tokens_per_s


def _run_baseline(
    client: Any,
    model: str,
    question: str,
    temperature: float,
    reasoning_effort: str | None,
    num_ctx: int | None,
) -> dict[str, Any]:
    start = time.perf_counter()
    extra = build_chat_kwargs(client, reasoning_effort=reasoning_effort, num_ctx=num_ctx)
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tokens_per_s: float | None = None
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            temperature=temperature,
            **extra,
        )
        answer = (resp.choices[0].message.content or "").strip()
        finish_reason, prompt_tokens, completion_tokens, tokens_per_s = (
            _extract_response_diagnostics(resp)
        )
        error = None if answer else "Resposta vazia do modelo."
    except Exception as exc:
        answer = ""
        error = f"{type(exc).__name__}: {exc}"
    latency_ms = int((time.perf_counter() - start) * 1000)
    return {
        "answer": answer,
        "latency_ms": latency_ms,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tokens_per_s": tokens_per_s,
        "tool_calls": [],
        "cypher_queries": [],
        "vector_chunks": [],
        "error": error,
    }


def _run_f1graph(agent: F1Agent, question: str) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        resp = agent.ask(question)
        return {
            "answer": resp.answer,
            "latency_ms": resp.latency_ms,
            "finish_reason": resp.finish_reason,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "tokens_per_s": resp.tokens_per_s,
            "tool_calls": [tc.model_dump() for tc in resp.tool_calls],
            "cypher_queries": [cq.model_dump() for cq in resp.cypher_queries],
            "vector_chunks": [vc.model_dump() for vc in resp.vector_chunks],
            "error": None if resp.answer.strip() else "Resposta vazia do agente.",
        }
    except Exception as exc:
        return {
            "answer": "",
            "latency_ms": int((time.perf_counter() - start) * 1000),
            "finish_reason": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "tokens_per_s": None,
            "tool_calls": [],
            "cypher_queries": [],
            "vector_chunks": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_benchmark(
    models: list[str],
    cases: list[BenchmarkCase],
    temperature: float,
    reasoning_effort: str | None,
    timeout_s: float,
    out_dir: Path,
) -> Path:
    settings = get_settings()
    container = build_container(settings)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_path = out_dir / f"run_{stamp}.json"

    runs: list[dict[str, Any]] = []
    client = create_llm_client(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=timeout_s,
        num_ctx=settings.llm_num_ctx,
    )

    try:
        for model in models:
            print(f"\n=== Modelo: {model} (warmup...) ===", flush=True)
            _warmup_model(client, model, reasoning_effort, settings.llm_num_ctx)

            agent = F1Agent(
                registry=container.registry,
                model=model,
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key,
                temperature=temperature,
                max_steps=settings.agent_max_steps,
                reasoning_effort=reasoning_effort,
                num_ctx=settings.llm_num_ctx,
                llm_client=client,
            )

            for idx, case in enumerate(cases, start=1):
                # Interleave baseline and f1graph per case to share thermal/system noise.
                for mode in ("baseline", "f1graph"):
                    result = (
                        _run_baseline(
                            client,
                            model,
                            case.question,
                            temperature,
                            reasoning_effort,
                            settings.llm_num_ctx,
                        )
                        if mode == "baseline"
                        else _run_f1graph(agent, case.question)
                    )
                    record = {
                        "case_id": case.id,
                        "category": case.category,
                        "era": case.era,
                        "eval_mode": case.eval_mode,
                        "model": model,
                        "mode": mode,
                        **result,
                    }
                    det = score_run(case, record)
                    record["deterministic"] = {
                        "facts_matched": det.facts_matched,
                        "facts_missing": det.facts_missing,
                        "fact_recall": det.fact_recall,
                        "expected_tools_hit": det.expected_tools_hit,
                        "expected_docs_hit": det.expected_docs_hit,
                        "evidence_facts_hit": det.evidence_facts_hit,
                        "evidence_ok": det.evidence_ok,
                        "citation_hit": det.citation_hit,
                        "answer_ok": det.answer_ok,
                        "attribution": det.attribution,
                    }
                    runs.append(record)
                    tok_info = (
                        f" | ctx={record['prompt_tokens']}"
                        if record.get("prompt_tokens") is not None
                        else ""
                    )
                    trunc_info = " | TRUNCATED" if record.get("finish_reason") == "length" else ""
                    print(
                        f"[{idx:02d}/{len(cases):02d}] {model} | {mode:8s} | {case.id:8s} | "
                        f"{det.attribution:24s} | {record['latency_ms']:5d} ms"
                        f"{tok_info}{trunc_info}",
                        flush=True,
                    )
                # Checkpoint after every case so partial runs are never lost.
                raw_path.write_text(
                    json.dumps(
                        {
                            "timestamp": stamp,
                            "models": models,
                            "temperature": temperature,
                            "case_count": len(cases),
                            "runs": runs,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
    finally:
        if hasattr(client, "close"):
            client.close()
        container.close()

    blind_full = build_blinded_judge_pack(cases, runs)
    blind_public = [{k: v for k, v in item.items() if k != "_meta"} for item in blind_full]
    blind_key = {item["blind_id"]: item["_meta"] for item in blind_full}

    (out_dir / f"blinded_judge_{stamp}.json").write_text(
        json.dumps(blind_public, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / f"blinded_key_{stamp}.json").write_text(
        json.dumps(blind_key, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary_md = render_markdown_report(cases, runs)
    (out_dir / f"summary_{stamp}.md").write_text(summary_md, encoding="utf-8")
    print(f"\nResultados salvos em: {raw_path}", flush=True)
    return raw_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa o benchmark F1Graph vs Baseline.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Lista de modelos Ollama a avaliar.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "benchmark" / "dataset.json",
        help="Caminho do arquivo JSON de casos.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "benchmark" / "results",
        help="Diretório de saída dos resultados.",
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="Subconjunto opcional de IDs de casos para execução rápida.",
    )
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--reasoning-effort", type=str, default="none")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    cases = load_dataset(args.dataset)
    if args.cases:
        wanted = set(args.cases)
        cases = [c for c in cases if c.id in wanted]
        if not cases:
            raise SystemExit(f"Nenhum caso encontrado para: {args.cases}")

    run_benchmark(
        models=args.models,
        cases=cases,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort or None,
        timeout_s=args.timeout,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
