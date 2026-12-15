import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from fastapi.testclient import TestClient
from openai import OpenAI

from benchmark.scorer import load_dataset, score_run
from f1graph.agent.llm_client import OllamaChatClient, build_chat_kwargs, create_llm_client
from f1graph.agent.orchestrator import F1Agent
from f1graph.api.app import AppContainer, create_app
from f1graph.config import Settings
from f1graph.graph.queries import GraphQueryService
from f1graph.graph.resolver import EntityRecord, EntityResolver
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

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, top_k: int = 3) -> list[VectorChunk]:
        self.calls.append((query, top_k))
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
    assert "Argumentos inválidos" in (bad.error or "")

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
    rag = _FakeRagStore()
    registry = ToolRegistry(graph=_FakeGraphService(), rag=rag)
    result = registry.execute("buscar_regras_f1", {"pergunta": "Como funciona o DRS?"})
    assert result.search is not None
    assert result.search.model_dump() == {
        "query": "Como funciona o DRS?",
        "embedding_model": "test-embedder",
        "top_k": 3,
    }
    assert result.vector_chunks[0].score == 0.91

    custom = registry.execute(
        "buscar_regras_f1",
        {"pergunta": "Como funcionam aerodinâmica ativa e Overtake Mode?", "top_k": 5},
    )
    assert custom.ok is True
    assert custom.search is not None
    assert custom.search.top_k == 5
    assert rag.calls == [
        ("Como funciona o DRS?", 3),
        ("Como funcionam aerodinâmica ativa e Overtake Mode?", 5),
    ]


def test_openai_tool_schemas_are_simplified_and_limits_validated() -> None:
    _, registry = _build_test_app()
    schemas = {tool["function"]["name"]: tool["function"] for tool in registry.openai_tools()}

    for spec in schemas.values():
        params = spec["parameters"]
        assert "title" not in params
        for prop in params["properties"].values():
            assert "title" not in prop
            assert "anyOf" not in prop
            assert prop.get("default") is not None or "default" not in prop

    assert "limite" in schemas["ranking"]["parameters"]["properties"]
    assert "top_k" in schemas["buscar_regras_f1"]["parameters"]["properties"]
    assert "limite" not in schemas["classificacao_temporada"]["parameters"]["properties"]
    assert "limite" not in schemas["resultado_corrida"]["parameters"]["properties"]

    assert schemas["perfil_entidade"]["parameters"]["properties"]["tipo"]["type"] == "string"
    assert "enum" in schemas["perfil_entidade"]["parameters"]["properties"]["tipo"]
    assert schemas["desempenho_piloto"]["parameters"]["properties"]["ano"]["type"] == "integer"

    for bad_args in (
        ("ranking", {"alvo": "pilotos", "metrica": "vitorias", "limite": 0}),
        ("ranking", {"alvo": "pilotos", "metrica": "vitorias", "limite": 26}),
        ("buscar_regras_f1", {"pergunta": "DRS", "top_k": 0}),
        ("buscar_regras_f1", {"pergunta": "DRS", "top_k": 7}),
    ):
        res = registry.execute(*bad_args)
        assert res.ok is False
        assert "Argumentos inválidos" in (res.error or "")

    explicit_null = registry.execute(
        "desempenho_piloto",
        {"piloto": "Senna", "equipe": None, "circuito": None, "ano": None},
    )
    assert explicit_null.ok is True


def test_graph_query_service_unbounded_outputs_compaction_and_ranking_limit() -> None:
    class _RecordingMemgraph:
        def __init__(self, responses: list[list[dict[str, Any]]]) -> None:
            self._responses = list(responses)
            self.executed: list[tuple[str, dict[str, Any]]] = []

        def query(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            self.executed.append((cypher, dict(params or {})))
            return self._responses.pop(0)

    resolver = EntityResolver(
        [
            EntityRecord("Piloto", "lewis-hamilton", "Lewis Hamilton"),
            EntityRecord("Equipe", "mercedes", "Mercedes"),
            EntityRecord("Circuito", "monaco", "Monaco"),
            EntityRecord("GrandePremio", "monaco", "Monaco"),
        ]
    )

    # 1. classificacao_temporada returns full drivers and constructors without LIMIT 10.
    standings_client = _RecordingMemgraph(
        [
            [{"total_corridas": 24}],
            [
                {"posicao": i, "piloto": f"P{i}", "pontos": float(30 - i), "campeao": i == 1}
                for i in range(1, 13)
            ],
            [
                {
                    "posicao": i,
                    "equipe": f"T{i}",
                    "motor_id": "ferrari",
                    "pontos": float(20 - i),
                    "campeao": i == 1,
                }
                for i in range(1, 12)
            ],
        ]
    )
    standings = GraphQueryService(standings_client, resolver).classificacao_temporada(2026)
    assert standings.ok is True
    assert len(standings.data["pilotos"]) == 12
    assert len(standings.data["equipes"]) == 11
    assert "LIMIT" not in standings.cypher_traces[1].query
    assert "LIMIT" not in standings.cypher_traces[2].query

    # 2. resultado_corrida compacts full resultados + sprint while keeping trace.rows raw.
    raw_race_rows = [
        {
            "piloto": "Charles Leclerc",
            "equipe": "Ferrari",
            "motor": "Ferrari",
            "posicao": 1,
            "posicao_texto": "1",
            "grid": 1,
            "posicao_classificacao": 1,
            "pole_position": True,
            "tempo_classificacao": "1:10.270",
            "pontos": 25.0,
            "status": "Finished",
            "categoria_status": "finished",
            "motivo_abandono": None,
            "volta_mais_rapida": True,
        },
        *[
            {
                "piloto": f"Driver {pos}",
                "equipe": "Team",
                "motor": "Engine",
                "posicao": pos,
                "posicao_texto": str(pos),
                "grid": pos,
                "posicao_classificacao": pos,
                "pole_position": False,
                "tempo_classificacao": None,
                "pontos": 0.0,
                "status": "Finished",
                "categoria_status": "finished",
                "motivo_abandono": None,
                "volta_mais_rapida": False,
            }
            for pos in range(2, 12)
        ],
        {
            "piloto": "DNF Driver",
            "equipe": "Cadillac",
            "motor": "Ferrari",
            "posicao": None,
            "posicao_texto": "DNF",
            "grid": 12,
            "posicao_classificacao": 12,
            "pole_position": False,
            "tempo_classificacao": None,
            "pontos": 0.0,
            "status": "Hydraulics",
            "categoria_status": "dnf",
            "motivo_abandono": "Hidráulico",
            "volta_mais_rapida": False,
        },
    ]
    sprint_rows = [
        {"piloto": f"S{i}", "equipe": "Team", "posicao": i, "pontos": 0.0, "status": "Finished"}
        for i in range(1, 11)
    ]
    race_meta = [
        {
            "id": "2026-monaco",
            "nome": "Monaco Grand Prix",
            "nome_oficial": "Monaco Grand Prix",
            "etapa": 8,
            "data": "2026-06-07",
            "voltas": 78,
            "gp_id": "monaco",
            "gp_nome": "Monaco",
            "circuit_id": "monaco",
            "circuito": "Monaco",
            "cidade": "Monte Carlo",
            "pais": "Monaco",
        }
    ]
    race_client = _RecordingMemgraph([race_meta, raw_race_rows, sprint_rows])
    race = GraphQueryService(race_client, resolver).resultado_corrida(2026, "Monaco")
    assert race.ok is True
    assert "top_10" not in race.data
    resultados = race.data["resultados"]
    assert len(resultados) == 12
    assert resultados[0]["pole_position"] is True
    assert resultados[0]["volta_mais_rapida"] is True
    assert resultados[0]["pontos"] == 25.0
    assert "motivo_abandono" not in resultados[0]
    assert "categoria_status" not in resultados[0]
    assert "motor" not in resultados[0]
    assert "posicao_texto" not in resultados[0]
    p11 = resultados[10]
    assert p11["posicao"] == 11
    assert "pontos" not in p11
    assert "pole_position" not in p11
    assert "volta_mais_rapida" not in p11
    assert "motivo_abandono" not in p11
    dnf = resultados[11]
    assert "posicao" not in dnf
    assert dnf["posicao_texto"] == "DNF"
    assert dnf["motivo_abandono"] == "Hidráulico"
    assert race.cypher_traces[1].rows == raw_race_rows
    assert race.cypher_traces[1].rows[10]["pole_position"] is False
    assert race.cypher_traces[1].rows[11]["posicao"] is None
    assert len(race.data["sprint"]) == 10
    assert "pontos" not in race.data["sprint"][0]
    assert "LIMIT" not in race.cypher_traces[2].query

    # 2b. resultado_corrida exposes mais_rapido_classificacao when fastest Q3 differs from pole.
    penalized_rows = [
        {
            **raw_race_rows[0],
            "piloto": "Max Verstappen",
            "posicao_classificacao": 1,
            "grid": 6,
            "pole_position": False,
            "tempo_classificacao": "1:46.168",
        },
        {
            **raw_race_rows[0],
            "piloto": "Charles Leclerc",
            "posicao": 3,
            "posicao_classificacao": 2,
            "grid": 1,
            "pole_position": True,
            "tempo_classificacao": "1:46.988",
        },
    ]
    penalized_client = _RecordingMemgraph([race_meta, penalized_rows, []])
    penalized_race = GraphQueryService(penalized_client, resolver).resultado_corrida(2026, "Monaco")
    assert penalized_race.data["pole_position_oficial"]["piloto"] == "Charles Leclerc"
    assert penalized_race.data["mais_rapido_classificacao"] == {
        "piloto": "Max Verstappen",
        "equipe": "Ferrari",
        "tempo_classificacao": "1:46.168",
        "grid_largada": 6,
    }

    # 3. desempenho_piloto removes LIMIT 8 on teammates and flags truncated race samples.
    perf_client = _RecordingMemgraph(
        [
            [
                {
                    "corridas": 10,
                    "vitorias": 5,
                    "podios": 8,
                    "poles": 4,
                    "melhor_resultado": 1,
                    "pontos": 200.0,
                }
            ],
            [
                {
                    "ano": 2024,
                    "etapa": i,
                    "corrida": f"GP {i}",
                    "equipe": "Mercedes",
                    "posicao": "1",
                    "grid": 1,
                    "pontos": 25.0,
                    "status": "Finished",
                }
                for i in range(5)
            ],
            [
                {
                    "companheiro": f"TM {i}",
                    "equipe": "Mercedes",
                    "ano": 2013 + i,
                    "etapa_inicio": 1,
                    "etapa_fim": 20,
                    "corridas": 20,
                }
                for i in range(9)
            ],
        ]
    )
    perf = GraphQueryService(perf_client, resolver).desempenho_piloto(
        "Lewis Hamilton", equipe="Mercedes", limite_corridas=5
    )
    assert perf.ok is True
    assert len(perf.data["companheiros"]) == 9
    assert "LIMIT" not in perf.cypher_traces[2].query
    assert perf.data["corridas_amostra_truncada"] is True

    # 4. ranking passes $limite for both title and race metric queries.
    rank_client = _RecordingMemgraph(
        [
            [{"nome": "Lewis Hamilton", "total": 7}],
            [{"nome": "Lewis Hamilton", "total": 105}],
        ]
    )
    svc = GraphQueryService(rank_client, resolver)
    titles_rank = svc.ranking(alvo="pilotos", metrica="titulos", limite=15)
    wins_rank = svc.ranking(alvo="pilotos", metrica="vitorias", limite=20)
    assert titles_rank.ok is True
    assert wins_rank.ok is True
    assert "LIMIT $limite" in titles_rank.cypher_traces[0].query
    assert titles_rank.cypher_traces[0].params["limite"] == 15
    assert "LIMIT $limite" in wins_rank.cypher_traces[0].query
    assert wins_rank.cypher_traces[0].params["limite"] == 20

    # 5. perfil_entidade returns all driver teammates without the legacy [:30] slice.
    profile_client = _RecordingMemgraph(
        [
            [{"nome": "Lewis Hamilton", "corridas": 350, "vitorias": 105}],
            [{"ano": 2020}],
            [
                {
                    "equipe": "Mercedes",
                    "ano": 2020,
                    "etapa_inicio": 1,
                    "etapa_fim": 17,
                    "corridas": 17,
                }
            ],
            [{"companheiro": f"TM {i}", "equipe": "Mercedes", "ano": 2007 + i} for i in range(32)],
        ]
    )
    profile = GraphQueryService(profile_client, resolver).perfil_entidade(
        "Lewis Hamilton", tipo="Piloto"
    )
    assert profile.ok is True
    assert len(profile.data["companheiros_de_equipe"]) == 32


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


def test_ollama_chat_client_payload_tool_calls_and_usage() -> None:
    captured_requests: list[tuple[str, dict[str, Any]]] = []
    responses = [
        {
            "model": "gemma4:12b",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "buscar_regras_f1",
                            "arguments": {"pergunta": "regra dos 107%"},
                        }
                    }
                ],
            },
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 1200,
            "eval_count": 30,
            "eval_duration": 1_000_000_000,
        },
        {
            "model": "gemma4:12b",
            "message": {"role": "assistant", "content": "Resposta truncada"},
            "done": True,
            "done_reason": "length",
            "prompt_eval_count": 4096,
            "eval_count": 50,
            "eval_duration": 2_000_000_000,
        },
    ]

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append((str(request.url), json.loads(request.content.decode("utf-8"))))
        return httpx.Response(200, json=responses.pop(0))

    http = httpx.Client(transport=httpx.MockTransport(_handler))
    client = OllamaChatClient(base_url="http://localhost:11434/v1", num_ctx=8192, http_client=http)
    assert client.chat_url == "http://localhost:11434/api/chat"

    first = client.chat.completions.create(
        model="gemma4:12b",
        messages=[{"role": "user", "content": "Explique a regra dos 107%"}],
        tools=[{"type": "function", "function": {"name": "buscar_regras_f1", "parameters": {}}}],
        tool_choice="auto",
        temperature=0.1,
        reasoning_effort="none",
    )
    assert first.choices[0].finish_reason == "stop"
    assert first.choices[0].message.tool_calls is not None
    tc = first.choices[0].message.tool_calls[0]
    assert tc.id == "call_1"
    assert tc.function.name == "buscar_regras_f1"
    assert json.loads(tc.function.arguments) == {"pergunta": "regra dos 107%"}
    assert first.usage is not None
    assert first.usage.prompt_tokens == 1200
    assert first.usage.completion_tokens == 30
    assert first.usage.eval_duration_ns == 1_000_000_000

    req1_url, req1_body = captured_requests[0]
    assert req1_url == "http://localhost:11434/api/chat"
    assert req1_body["stream"] is False
    assert req1_body["think"] is False
    assert req1_body["options"] == {"temperature": 0.1, "num_ctx": 8192}

    second = client.chat.completions.create(
        model="gemma4:12b",
        messages=[
            {"role": "user", "content": "Explique a regra dos 107%"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": tc.id,
                "name": "buscar_regras_f1",
                "content": '{"ok": true}',
            },
        ],
        temperature=0.1,
        reasoning_effort="none",
    )
    assert second.choices[0].finish_reason == "length"
    _, req2_body = captured_requests[1]
    assert req2_body["messages"][1]["tool_calls"][0]["function"]["arguments"] == {
        "pergunta": "regra dos 107%"
    }
    assert req2_body["messages"][2]["tool_name"] == "buscar_regras_f1"

    ollama_factory = create_llm_client(
        base_url="http://localhost:11434/v1", api_key="ollama", num_ctx=8192
    )
    assert isinstance(ollama_factory, OllamaChatClient)
    assert build_chat_kwargs(ollama_factory, reasoning_effort="none", num_ctx=8192) == {
        "reasoning_effort": "none",
        "num_ctx": 8192,
    }
    ollama_factory.close()

    openai_factory = create_llm_client(
        base_url="https://api.openai.com/v1", api_key="sk-test", num_ctx=8192
    )
    assert isinstance(openai_factory, OpenAI)
    assert build_chat_kwargs(openai_factory, reasoning_effort="none", num_ctx=8192) == {
        "reasoning_effort": "none"
    }
    openai_factory.close()


def test_agent_deduplicates_repeated_rag_chunks_and_reports_token_diagnostics() -> None:
    class _MultiStepCompletions:
        def __init__(self) -> None:
            self.step = 0
            self.tool_messages_seen: list[dict[str, Any]] = []

        def create(self, **kwargs: Any) -> Any:
            self.step += 1
            for msg in kwargs["messages"]:
                if msg.get("role") == "tool" and msg not in self.tool_messages_seen:
                    self.tool_messages_seen.append(msg)

            if self.step in (1, 2):
                tc = SimpleNamespace(
                    id=f"call_{self.step}",
                    function=SimpleNamespace(
                        name="buscar_regras_f1",
                        arguments=json.dumps({"pergunta": f"DRS busca {self.step}"}),
                    ),
                )
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            message=SimpleNamespace(content="", tool_calls=[tc]),
                        )
                    ],
                    usage=SimpleNamespace(
                        prompt_tokens=1000 * self.step,
                        completion_tokens=20,
                        eval_duration_ns=500_000_000,
                    ),
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content="O DRS reduz o arrasto.", tool_calls=[]),
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=2500,
                    completion_tokens=60,
                    eval_duration_ns=1_000_000_000,
                ),
            )

    rag = _FakeRagStore()
    registry = ToolRegistry(graph=_FakeGraphService(), rag=rag)
    completions = _MultiStepCompletions()
    fake_llm = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    agent = F1Agent(registry=registry, model="gemma4:12b", llm_client=fake_llm)

    resp = agent.ask("Como funciona o DRS?")
    assert len(resp.tool_calls) == 2
    assert len(resp.vector_chunks) == 2

    first_payload = json.loads(completions.tool_messages_seen[0]["content"])
    second_payload = json.loads(completions.tool_messages_seen[1]["content"])
    assert len(first_payload["data"]) == 1
    assert second_payload["data"] == []
    assert "já foram fornecidos" in second_payload["nota"]

    assert resp.finish_reason == "stop"
    assert resp.prompt_tokens == 2500
    assert resp.completion_tokens == 100
    assert resp.tokens_per_s == 50.0


def test_comparar_pilotos_uses_unambiguous_output_keys() -> None:
    class _RecordingMemgraph:
        def __init__(self, responses: list[list[dict[str, Any]]]) -> None:
            self._responses = list(responses)

        def query(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            return self._responses.pop(0)

    resolver = EntityResolver(
        [
            EntityRecord("Piloto", "ayrton-senna", "Ayrton Senna"),
            EntityRecord("Piloto", "alain-prost", "Alain Prost"),
        ]
    )
    client = _RecordingMemgraph(
        [
            [
                {
                    "corridas_em_comum": 140,
                    "primeiro_ano": 1984,
                    "ultimo_ano": 1993,
                    "a_frente_corrida": 40,
                    "b_frente_corrida": 36,
                    "a_frente_classificacao": 90,
                    "b_frente_classificacao": 50,
                    "a_vitorias": 39,
                    "b_vitorias": 42,
                    "a_podios": 76,
                    "b_podios": 86,
                    "a_poles": 59,
                    "b_poles": 23,
                    "a_pontos": 592.5,
                    "b_pontos": 656.5,
                }
            ],
            [
                {
                    "ano": 1988,
                    "equipe": "McLaren",
                    "etapa_inicio": 1,
                    "etapa_fim": 16,
                    "corridas": 16,
                },
                {
                    "ano": 1989,
                    "equipe": "McLaren",
                    "etapa_inicio": 1,
                    "etapa_fim": 16,
                    "corridas": 16,
                },
            ],
        ]
    )
    result = GraphQueryService(client, resolver).comparar_pilotos("Ayrton Senna", "Alain Prost")
    assert result.ok is True
    assert "confronto_direto" not in result.data
    assert "numeros_nas_corridas_em_comum" not in result.data
    assert result.data["placar_confronto_direto_quem_ficou_a_frente"] == {
        "corrida_vezes_a_frente": {"Ayrton Senna": 40, "Alain Prost": 36},
        "classificacao_vezes_a_frente": {"Ayrton Senna": 90, "Alain Prost": 50},
    }
    assert result.data["totais_individuais_nas_corridas_em_comum"]["Ayrton Senna"] == {
        "vitorias_em_gp": 39,
        "podios": 76,
        "poles": 59,
        "pontos": 592.5,
    }

    cases = load_dataset(Path(__file__).resolve().parents[1] / "benchmark" / "dataset.json")
    rel_02 = next(c for c in cases if c.id == "rel_02")
    scored = score_run(
        rel_02,
        {
            "case_id": rel_02.id,
            "model": "gemma4:12b",
            "mode": "f1graph",
            "answer": (
                "Senna venceu em corrida 40 a 36 e em classificacao 90 a 50; "
                "companheiros em 1988 e 1989."
            ),
            "tool_calls": [{"tool": "comparar_pilotos", "ok": True, "data": result.data}],
            "vector_chunks": [],
            "error": None,
        },
    )
    assert scored.evidence_facts_hit is True
    assert scored.evidence_ok is True
    assert scored.attribution == "ancorado_correto"
