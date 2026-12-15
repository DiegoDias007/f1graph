"""Deterministic scoring, 4-quadrant attribution, and report generation for F1Graph benchmarks."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Literal

EvalMode = Literal["deterministic", "hybrid", "out_of_scope"]
Attribution = Literal[
    "ancorado_correto",
    "erro_recuperacao",
    "alucinacao_sintese",
    "acerto_por_memoria",
    "abstencao_correta",
    "alucinacao_fora_de_escopo",
    "pendente_juiz",
    "erro_execucao",
]


@dataclass(frozen=True)
class FactSpec:
    label: str
    patterns: tuple[str, ...]


@dataclass(frozen=True)
class BenchmarkCase:
    id: str
    category: str
    era: str
    eval_mode: EvalMode
    question: str
    expected_tools: tuple[str, ...]
    expected_docs: tuple[str, ...]
    expected_sources: tuple[str, ...]
    required_facts: tuple[FactSpec, ...]
    evidence_facts: tuple[FactSpec, ...]
    ground_truth: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BenchmarkCase:
        return cls(
            id=raw["id"],
            category=raw["category"],
            era=raw["era"],
            eval_mode=raw["eval_mode"],
            question=raw["question"],
            expected_tools=tuple(raw.get("expected_tools", [])),
            expected_docs=tuple(raw.get("expected_docs", [])),
            expected_sources=tuple(raw.get("expected_sources", [])),
            required_facts=tuple(
                FactSpec(label=f["label"], patterns=tuple(f["patterns"]))
                for f in raw.get("required_facts", [])
            ),
            evidence_facts=tuple(
                FactSpec(label=f["label"], patterns=tuple(f["patterns"]))
                for f in raw.get("evidence_facts", [])
            ),
            ground_truth=raw["ground_truth"],
        )


@dataclass
class DeterministicScore:
    facts_matched: list[str] = field(default_factory=list)
    facts_missing: list[str] = field(default_factory=list)
    fact_recall: float | None = None
    expected_tools_hit: bool | None = None
    expected_docs_hit: bool | None = None
    evidence_facts_hit: bool | None = None
    evidence_ok: bool | None = None
    citation_hit: bool | None = None
    answer_ok: bool | None = None
    attribution: Attribution = "pendente_juiz"


def normalize_text(text: str) -> str:
    """Lowercase and strip diacritics for accent-insensitive Portuguese matching."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower()


def load_dataset(path: Path) -> list[BenchmarkCase]:
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    return [BenchmarkCase.from_dict(item) for item in raw_items]


def _match_facts(text: str, facts: tuple[FactSpec, ...]) -> tuple[list[str], list[str]]:
    norm = normalize_text(text)
    matched: list[str] = []
    missing: list[str] = []
    for fact in facts:
        if any(re.search(pattern, norm) for pattern in fact.patterns):
            matched.append(fact.label)
        else:
            missing.append(fact.label)
    return matched, missing


def _serialize_evidence(
    tool_calls: list[dict[str, Any]], vector_chunks: list[dict[str, Any]]
) -> str:
    parts: list[str] = []
    for tc in tool_calls:
        if tc.get("ok") and tc.get("data") is not None:
            parts.append(json.dumps(tc["data"], ensure_ascii=False))
    for chunk in vector_chunks:
        parts.append(
            f"{chunk.get('doc_id', '')} {chunk.get('source', '')} {chunk.get('content', '')}"
        )
    return "\n".join(parts)


def classify_attribution(
    mode: str,
    eval_mode: EvalMode,
    error: str | None,
    evidence_ok: bool | None,
    answer_ok: bool | None,
) -> Attribution:
    if error:
        return "erro_execucao"
    if answer_ok is None:
        return "pendente_juiz"
    if eval_mode == "out_of_scope":
        return "abstencao_correta" if answer_ok else "alucinacao_fora_de_escopo"
    if mode == "baseline":
        return "acerto_por_memoria" if answer_ok else "alucinacao_sintese"
    if evidence_ok:
        return "ancorado_correto" if answer_ok else "alucinacao_sintese"
    return "acerto_por_memoria" if answer_ok else "erro_recuperacao"


def score_run(
    case: BenchmarkCase,
    run: dict[str, Any],
    judge_verdict: dict[str, Any] | None = None,
) -> DeterministicScore:
    """Compute deterministic checks and 4-quadrant attribution for a single run."""
    mode = run["mode"]
    error = run.get("error")
    answer = run.get("answer") or ""
    tool_calls: list[dict[str, Any]] = run.get("tool_calls") or []
    vector_chunks: list[dict[str, Any]] = run.get("vector_chunks") or []

    matched, missing = _match_facts(answer, case.required_facts)
    fact_recall = (
        len(matched) / len(case.required_facts) if case.required_facts else None
    )

    expected_tools_hit: bool | None = None
    expected_docs_hit: bool | None = None
    evidence_facts_hit: bool | None = None
    evidence_ok: bool | None = None
    citation_hit: bool | None = None

    if mode == "f1graph":
        if case.expected_tools:
            called_ok = {tc["tool"] for tc in tool_calls if tc.get("ok")}
            expected_tools_hit = all(t in called_ok for t in case.expected_tools)

        if case.expected_docs:
            retrieved_docs = {c.get("doc_id", "") for c in vector_chunks}
            expected_docs_hit = all(d in retrieved_docs for d in case.expected_docs)

        if case.evidence_facts:
            evidence_blob = _serialize_evidence(tool_calls, vector_chunks)
            ev_matched, ev_missing = _match_facts(evidence_blob, case.evidence_facts)
            evidence_facts_hit = len(ev_missing) == 0 and len(ev_matched) == len(
                case.evidence_facts
            )

        checks = [
            flag
            for flag in (expected_tools_hit, expected_docs_hit, evidence_facts_hit)
            if flag is not None
        ]
        evidence_ok = all(checks) if checks else None

    if case.expected_sources:
        norm_answer = normalize_text(answer)
        citation_hit = any(
            normalize_text(src) in norm_answer for src in case.expected_sources
        )

    answer_ok: bool | None = None
    if error:
        answer_ok = False
    elif case.eval_mode == "deterministic":
        answer_ok = fact_recall == 1.0
    elif judge_verdict is not None:
        answer_ok = bool(judge_verdict.get("pass"))

    attribution = classify_attribution(
        mode=mode,
        eval_mode=case.eval_mode,
        error=error,
        evidence_ok=evidence_ok,
        answer_ok=answer_ok,
    )

    return DeterministicScore(
        facts_matched=matched,
        facts_missing=missing,
        fact_recall=fact_recall,
        expected_tools_hit=expected_tools_hit,
        expected_docs_hit=expected_docs_hit,
        evidence_facts_hit=evidence_facts_hit,
        evidence_ok=evidence_ok,
        citation_hit=citation_hit,
        answer_ok=answer_ok,
        attribution=attribution,
    )


def build_blinded_judge_pack(
    cases: list[BenchmarkCase], runs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Export subjective/hybrid/out-of-scope runs with sanitized labels for blind judging."""
    case_map = {c.id: c for c in cases}
    items: list[dict[str, Any]] = []
    idx = 0
    for run in runs:
        case = case_map[run["case_id"]]
        if case.eval_mode == "deterministic":
            continue
        idx += 1
        items.append(
            {
                "blind_id": f"item_{idx:03d}",
                "case_id": case.id,
                "category": case.category,
                "eval_mode": case.eval_mode,
                "question": case.question,
                "ground_truth": case.ground_truth,
                "answer": run.get("answer") or "",
                "error": run.get("error"),
                # Keep private mapping out of the blinded view by storing it separately.
                "_meta": {"model": run["model"], "mode": run["mode"]},
            }
        )
    return items


def render_markdown_report(
    cases: list[BenchmarkCase],
    runs: list[dict[str, Any]],
    judge_verdicts: dict[tuple[str, str, str], dict[str, Any]] | None = None,
) -> str:
    """Render comparative Markdown tables for baseline vs f1graph across models."""
    verdicts = judge_verdicts or {}
    case_map = {c.id: c for c in cases}

    scored_rows: list[tuple[BenchmarkCase, dict[str, Any], DeterministicScore]] = []
    for run in runs:
        case = case_map[run["case_id"]]
        verdict = verdicts.get((run["case_id"], run["model"], run["mode"]))
        scored_rows.append((case, run, score_run(case, run, verdict)))

    models = sorted({r["model"] for r in runs})
    lines: list[str] = [
        "# Benchmark F1Graph vs Baseline",
        "",
        f"Casos avaliados: {len(cases)} | Execucoes totais: {len(runs)}",
        "",
        "## Resumo geral por modelo e modo",
        "",
        (
            "| Modelo | Modo | Acerto geral | Pre-2024 | Recente 2025-2026 | "
            "Regras + Hibridas | Fora de escopo | Citacao RAG | Latencia mediana (ms) | "
            "Truncados | Erros |"
        ),
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _pct(rows: list[tuple[BenchmarkCase, dict[str, Any], DeterministicScore]]) -> str:
        judged = [s for _, _, s in rows if s.answer_ok is not None]
        if not judged:
            return "pendente"
        ok = sum(1 for s in judged if s.answer_ok)
        return f"{ok}/{len(judged)} ({100 * ok / len(judged):.0f}%)"

    for model in models:
        for mode in ("baseline", "f1graph"):
            subset = [x for x in scored_rows if x[1]["model"] == model and x[1]["mode"] == mode]
            if not subset:
                continue
            pre = [x for x in subset if x[0].era == "pre_2024"]
            rec = [x for x in subset if x[0].era == "recent_2025_2026"]
            rules_hyb = [x for x in subset if x[0].era in ("rules", "hybrid")]
            oos = [x for x in subset if x[0].era == "out_of_scope"]
            cit_rows = [x[2].citation_hit for x in subset if x[2].citation_hit is not None]
            cit_str = (
                f"{sum(cit_rows)}/{len(cit_rows)} ({100 * sum(cit_rows) / len(cit_rows):.0f}%)"
                if cit_rows
                else "-"
            )
            latencies = [x[1]["latency_ms"] for x in subset if not x[1].get("error")]
            med_lat = f"{int(median(latencies))}" if latencies else "-"
            truncated = sum(1 for x in subset if x[1].get("finish_reason") == "length")
            errors = sum(1 for x in subset if x[1].get("error"))
            lines.append(
                f"| `{model}` | `{mode}` | {_pct(subset)} | {_pct(pre)} | {_pct(rec)} | "
                f"{_pct(rules_hyb)} | {_pct(oos)} | {cit_str} | {med_lat} | "
                f"{truncated} | {errors} |"
            )

    lines.extend(
        [
            "",
            "## Diagnostico de ancoragem no F1Graph (recuperacao vs alucinacao)",
            "",
            (
                "| Modelo | Ancorado correto | Erro de recuperacao | Alucinacao de sintese | "
                "Acerto por memoria | Abstencao correta | Alucinacao fora de escopo | "
                "Pendente juiz | Tool match | Doc RAG match |"
            ),
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for model in models:
        subset = [x for x in scored_rows if x[1]["model"] == model and x[1]["mode"] == "f1graph"]
        if not subset:
            continue
        counts: dict[str, int] = {}
        for _, _, s in subset:
            counts[s.attribution] = counts.get(s.attribution, 0) + 1
        tool_flags = [
            s.expected_tools_hit for _, _, s in subset if s.expected_tools_hit is not None
        ]
        doc_flags = [
            s.expected_docs_hit for _, _, s in subset if s.expected_docs_hit is not None
        ]
        tool_str = f"{sum(tool_flags)}/{len(tool_flags)}" if tool_flags else "-"
        doc_str = f"{sum(doc_flags)}/{len(doc_flags)}" if doc_flags else "-"
        lines.append(
            f"| `{model}` | {counts.get('ancorado_correto', 0)} | "
            f"{counts.get('erro_recuperacao', 0)} | {counts.get('alucinacao_sintese', 0)} | "
            f"{counts.get('acerto_por_memoria', 0)} | {counts.get('abstencao_correta', 0)} | "
            f"{counts.get('alucinacao_fora_de_escopo', 0)} | {counts.get('pendente_juiz', 0)} | "
            f"{tool_str} | {doc_str} |"
        )

    return "\n".join(lines) + "\n"
