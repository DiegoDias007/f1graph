from pathlib import Path
from types import SimpleNamespace
from typing import Any

from benchmark.run_benchmark import _run_baseline, _run_f1graph
from benchmark.scorer import (
    BenchmarkCase,
    FactSpec,
    load_dataset,
    render_markdown_report,
    score_run,
)
from f1graph.models import AskResponse

DATASET_PATH = Path(__file__).resolve().parents[1] / "benchmark" / "dataset.json"


def _sample_graph_case() -> BenchmarkCase:
    return BenchmarkCase(
        id="hist_03",
        category="fatos_historicos",
        era="pre_2024",
        eval_mode="deterministic",
        question="Quantas vitorias, podios e poles Schumacher teve pela Ferrari?",
        expected_tools=("desempenho_piloto",),
        expected_docs=(),
        expected_sources=(),
        required_facts=(
            FactSpec("vitorias_72", (r"(?<!\d)72(?!\d)",)),
            FactSpec("podios_116", (r"(?<!\d)116(?!\d)",)),
            FactSpec("poles_58", (r"(?<!\d)58(?!\d)",)),
        ),
        evidence_facts=(
            FactSpec("vitorias_72", (r"(?<!\d)72(?!\d)",)),
            FactSpec("podios_116", (r"(?<!\d)116(?!\d)",)),
            FactSpec("poles_58", (r"(?<!\d)58(?!\d)",)),
        ),
        ground_truth="72 vitorias, 116 podios, 58 poles.",
    )


def test_dataset_schema_and_counts() -> None:
    cases = load_dataset(DATASET_PATH)
    assert len(cases) == 20
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids))
    assert sum(1 for c in cases if c.era == "pre_2024") == 9
    assert sum(1 for c in cases if c.era == "recent_2025_2026") == 3
    assert sum(1 for c in cases if c.era == "out_of_scope") == 2


def test_scorer_detects_four_quadrants_and_known_bad_controls() -> None:
    case = _sample_graph_case()
    good_tool = [
        {
            "tool": "desempenho_piloto",
            "ok": True,
            "data": {"resumo": {"vitorias": 72, "podios": 116, "poles": 58}},
        }
    ]

    anchored = score_run(
        case,
        {
            "case_id": case.id,
            "model": "gemma4:12b",
            "mode": "f1graph",
            "answer": "Schumacher conquistou 72 vitorias, 116 podios e 58 poles pela Ferrari.",
            "tool_calls": good_tool,
            "vector_chunks": [],
            "error": None,
        },
    )
    assert anchored.answer_ok is True
    assert anchored.evidence_ok is True
    assert anchored.attribution == "ancorado_correto"

    # Known-bad control 1: evidence had the right numbers, model hallucinated 91/155/68.
    hallucination = score_run(
        case,
        {
            "case_id": case.id,
            "model": "gemma4:12b",
            "mode": "f1graph",
            "answer": "Schumacher teve 91 vitorias, 155 podios e 68 poles pela Ferrari.",
            "tool_calls": good_tool,
            "vector_chunks": [],
            "error": None,
        },
    )
    assert hallucination.answer_ok is False
    assert hallucination.evidence_ok is True
    assert hallucination.attribution == "alucinacao_sintese"

    # Known-bad control 2: wrong tool called, wrong numbers returned.
    retrieval_err = score_run(
        case,
        {
            "case_id": case.id,
            "model": "gemma4:12b",
            "mode": "f1graph",
            "answer": "Nao encontrei os numeros exatos.",
            "tool_calls": [{"tool": "ranking", "ok": True, "data": {"ranking": []}}],
            "vector_chunks": [],
            "error": None,
        },
    )
    assert retrieval_err.answer_ok is False
    assert retrieval_err.evidence_ok is False
    assert retrieval_err.attribution == "erro_recuperacao"

    # Control 3: no tool called, but model answered from parametric memory.
    memory_hit = score_run(
        case,
        {
            "case_id": case.id,
            "model": "gemma4:12b",
            "mode": "f1graph",
            "answer": "Foram 72 vitorias, 116 podios e 58 poles.",
            "tool_calls": [],
            "vector_chunks": [],
            "error": None,
        },
    )
    assert memory_hit.answer_ok is True
    assert memory_hit.evidence_ok is False
    assert memory_hit.attribution == "acerto_por_memoria"


def test_scorer_checks_rag_citations_and_renders_report() -> None:
    cases = load_dataset(DATASET_PATH)
    rule_case = next(c for c in cases if c.id == "rule_01")

    with_citation = score_run(
        rule_case,
        {
            "case_id": rule_case.id,
            "model": "gemma4:12b",
            "mode": "f1graph",
            "answer": (
                "A pole oficial e de quem faz o melhor tempo no Q3, mesmo com punicao de grid. "
                "A regra dos 107% vale no Q1. Fonte: Regulamento Esportivo da FIA."
            ),
            "tool_calls": [{"tool": "buscar_regras_f1", "ok": True, "data": []}],
            "vector_chunks": [
                {
                    "doc_id": "classificacao_e_sprint.md",
                    "source": "FIA Formula One Sporting Regulations",
                    "content": "No Q3 define pole; no Q1 regra dos 107%.",
                }
            ],
            "error": None,
        },
        judge_verdict={"pass": True},
    )
    assert with_citation.expected_docs_hit is True
    assert with_citation.citation_hit is True
    assert with_citation.attribution == "ancorado_correto"

    no_citation = score_run(
        rule_case,
        {
            "case_id": rule_case.id,
            "model": "gemma4:12b",
            "mode": "f1graph",
            "answer": "A pole oficial e no Q3, punicao muda o grid e 107% vale no Q1.",
            "tool_calls": [{"tool": "buscar_regras_f1", "ok": True, "data": []}],
            "vector_chunks": [
                {
                    "doc_id": "classificacao_e_sprint.md",
                    "source": "FIA Formula One Sporting Regulations",
                    "content": "No Q3 define pole; no Q1 regra dos 107%.",
                }
            ],
            "error": None,
        },
        judge_verdict={"pass": True},
    )
    assert no_citation.citation_hit is False

    report = render_markdown_report(
        [rule_case],
        [
            {
                "case_id": rule_case.id,
                "model": "gemma4:12b",
                "mode": "f1graph",
                "answer": "ok",
                "latency_ms": 1200,
                "finish_reason": "length",
                "prompt_tokens": 4096,
                "completion_tokens": 120,
                "tokens_per_s": 32.5,
                "tool_calls": [],
                "vector_chunks": [],
                "error": None,
            }
        ],
        judge_verdicts={(rule_case.id, "gemma4:12b", "f1graph"): {"pass": True}},
    )
    assert "`gemma4:12b`" in report
    assert "Diagnostico de ancoragem" in report
    assert "| Truncados | Erros |" in report
    assert "| 1200 | 1 | 0 |" in report


def test_benchmark_runner_records_token_and_finish_reason_diagnostics() -> None:
    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content="Resposta direta."),
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=320,
                    completion_tokens=40,
                    eval_duration_ns=800_000_000,
                ),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    base = _run_baseline(
        fake_client,
        model="gemma4:12b",
        question="Quem venceu?",
        temperature=0.1,
        reasoning_effort="none",
        num_ctx=8192,
    )
    assert base["finish_reason"] == "stop"
    assert base["prompt_tokens"] == 320
    assert base["completion_tokens"] == 40
    assert base["tokens_per_s"] == 50.0

    class _FakeAgent:
        def ask(self, question: str) -> AskResponse:
            return AskResponse(
                question=question,
                answer="Resposta ancorada.",
                model="gemma4:12b",
                latency_ms=950,
                finish_reason="length",
                prompt_tokens=4096,
                completion_tokens=180,
                tokens_per_s=28.4,
            )

    graph_run = _run_f1graph(_FakeAgent(), "Quem venceu?")
    assert graph_run["finish_reason"] == "length"
    assert graph_run["prompt_tokens"] == 4096
    assert graph_run["completion_tokens"] == 180
    assert graph_run["tokens_per_s"] == 28.4
