import json
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from f1graph.agent.orchestrator import F1Agent
from f1graph.api.app import AppContainer, create_app
from f1graph.config import Settings
from f1graph.models import CypherTrace, SchemaSummary, ToolResult, VectorChunk
from f1graph.tools.registry import ToolRegistry


class _FakeMemgraph:
    def ping(self) -> bool:
        return True

    def close(self) -> None:
        pass


class _FakeGraphService:
    def get_schema_summary(self) -> SchemaSummary:
        return SchemaSummary(
            nodes={"Piloto": 921, "Corrida": 1172},
            relationships={"OBTEVE": 27797},
            seasons_range=(1950, 2026),
        )

    def resultado_corrida(self, ano: int, gp_ou_circuito: str) -> ToolResult:
        return ToolResult(
            ok=True,
            data={
                "corrida": {"nome": "Monaco Grand Prix", "ano": ano},
                "pole_position_oficial": {"piloto": "Charles Leclerc", "equipe": "Ferrari"},
            },
            cypher_traces=[
                CypherTrace(
                    tool="resultado_corrida",
                    query="MATCH (r:Corrida {ano: $ano}) RETURN r",
                    params={"ano": ano},
                    row_count=1,
                )
            ],
        )

    def __getattr__(self, name: str) -> Any:
        def _default(**kwargs: Any) -> ToolResult:
            return ToolResult(ok=True, data={"called": name, "kwargs": kwargs})

        return _default


class _FakeRagStore:
    embedding_model = "test-embedder"
    size = 25

    def search(self, query: str, top_k: int = 3) -> list[VectorChunk]:
        return [
            VectorChunk(
                doc_id="drs_e_ultrapassagem.md",
                title="DRS",
                section="Como funciona o DRS",
                source="FIA Sporting Regulations",
                content="O DRS reduz o arrasto aerodinamico em retas.",
                score=0.91,
            )
        ]


class _FakeCompletions:
    def __init__(self) -> None:
        self._turn = 0

    def create(self, **kwargs: Any) -> Any:
        self._turn += 1
        if self._turn == 1:
            tc = SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(
                    name="resultado_corrida",
                    arguments=json.dumps({"ano": 2024, "gp_ou_circuito": "Monaco"}),
                ),
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            "Charles Leclerc fez a pole position no GP de Monaco de 2024 "
                            "pela Ferrari."
                        ),
                        tool_calls=[],
                    )
                )
            ]
        )


def _build_test_app():
    graph = _FakeGraphService()
    rag = _FakeRagStore()
    registry = ToolRegistry(graph=graph, rag=rag)
    fake_llm = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    agent = F1Agent(registry=registry, model="gemma4:12b", llm_client=fake_llm)
    container = AppContainer(
        settings=Settings(),
        memgraph=_FakeMemgraph(),
        graph=graph,
        rag=rag,
        registry=registry,
        agent=agent,
    )
    return create_app(container=container), registry


def test_tool_registry_validates_boundary_inputs() -> None:
    _, registry = _build_test_app()
    assert len(registry.tool_names()) == 8

    bad = registry.execute("resultado_corrida", {"ano": 1800, "gp_ou_circuito": "Monaco"})
    assert bad.ok is False
    assert "Argumentos invalidos" in (bad.error or "")

    bad_grid = registry.execute("grid_temporada", {"ano": 1900})
    assert bad_grid.ok is False

    unknown = registry.execute("ferramenta_inexistente", {})
    assert unknown.ok is False


def test_api_endpoints_and_agent_trace() -> None:
    app, _ = _build_test_app()
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        schema = client.get("/api/schema")
        assert schema.status_code == 200
        assert schema.json()["nodes"]["Piloto"] == 921

        examples = client.get("/api/examples")
        assert examples.status_code == 200
        assert len(examples.json()) >= 5

        tools = client.get("/api/tools")
        assert tools.status_code == 200
        assert len(tools.json()) == 8

        ask = client.post(
            "/api/ask",
            json={"question": "Quem fez a pole no GP de Monaco de 2024?"},
        )
        assert ask.status_code == 200
        body = ask.json()
        assert "Leclerc" in body["answer"]
        assert body["tool_calls"][0]["tool"] == "resultado_corrida"
        assert body["tool_calls"][0]["data"]["pole_position_oficial"]["piloto"] == "Charles Leclerc"
        assert len(body["cypher_queries"]) == 1


def test_stream_reports_tools_and_response() -> None:
    app, _ = _build_test_app()
    with TestClient(app) as client:
        response = client.post("/api/ask/stream", json={"question": "Quem fez a pole?"})
        assert response.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line.removeprefix("data: ")) for line in response.iter_lines() if line]
        assert [e["type"] for e in events] == ["start", "tool", "result", "done"]
        assert events[1]["tool"] == "resultado_corrida"
        assert events[2]["queries"][0]["params"] == {"ano": 2024}
        assert "Leclerc" in events[3]["response"]["answer"]


def test_history_is_scoped_to_each_request() -> None:
    class Recorder:
        def __init__(self) -> None:
            self.prompts = []

        def create(self, **kwargs: Any) -> Any:
            self.prompts.append(kwargs["messages"][1:])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))])

    app, _ = _build_test_app()
    recorder = Recorder()
    with TestClient(app) as client:
        app.state.container.agent._client.chat.completions = recorder
        question = {"question": "E em 2023?"}
        turn = {"question": "Quem venceu em 2024?", "answer": "Leclerc"}
        assert client.post("/api/ask", json={**question, "history": [turn]}).is_success
        assert client.post("/api/ask", json=question).is_success
        assert client.post("/api/ask", json={**question, "history": [turn] * 5}).status_code == 422
        current = {"role": "user", "content": question["question"]}
        assert recorder.prompts == [
            [
                {"role": "user", "content": turn["question"]},
                {"role": "assistant", "content": turn["answer"]},
                current,
            ],
            [current],
        ]


def test_vector_metadata_matches_the_executed_search() -> None:
    _, registry = _build_test_app()
    result = registry.execute("buscar_regras_f1", {"pergunta": "Como funciona o DRS?"})
    assert result.search is not None
    assert result.search.model_dump() == {
        "query": "Como funciona o DRS?",
        "embedding_model": "test-embedder",
        "top_k": 3,
    }
    assert result.vector_chunks[0].score == 0.91


def test_graph_exploration_checks_the_row_and_binds_returned_names() -> None:
    app, _ = _build_test_app()
    row = {"nome": "O'Connor", "total": 2}
    trace = CypherTrace(
        tool="ranking",
        query=(
            "MATCH (p:Piloto)-[:OBTEVE]->(r:Resultado) WHERE r.posicao = 1 "
            "RETURN p.nome AS nome, count(r) AS total ORDER BY total DESC"
        ),
        rows=[row],
        row_count=1,
    )
    payload = {
        "tool": "ranking",
        "arguments": {"alvo": "pilotos", "metrica": "vitorias"},
        "query_index": 0,
        "row": row,
    }
    with TestClient(app) as client:
        container = app.state.container
        container.graph.ranking = lambda **_: ToolResult(cypher_traces=[trace])
        container.memgraph.query = lambda query, params: []
        response = client.post("/api/explore", json=payload)
        assert response.is_success
        body = response.json()
        assert "r.posicao = 1" in body["query"]
        assert "p.nome = $row_nome" in body["query"]
        assert "O'Connor" not in body["query"]
        assert body["params"]["row_nome"] == "O'Connor"
        for invalid in [{"row": {"nome": "Outro"}}, {"query_index": 2}, {"tool": "unknown"}]:
            assert client.post("/api/explore", json=payload | invalid).status_code == 422
