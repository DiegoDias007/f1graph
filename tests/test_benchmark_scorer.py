from pathlib import Path

from benchmark.scorer import (
    BenchmarkCase,
    FactSpec,
    load_dataset,
    render_markdown_report,
    score_run,
)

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
                "tool_calls": [],
                "vector_chunks": [],
                "error": None,
            }
        ],
        judge_verdicts={(rule_case.id, "gemma4:12b", "f1graph"): {"pass": True}},
    )
    assert "`gemma4:12b`" in report
    assert "Diagnostico de ancoragem" in report
