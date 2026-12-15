from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import TypeAdapter

from f1graph.agent.orchestrator import F1Agent
from f1graph.config import PROJECT_ROOT, Settings, get_settings
from f1graph.graph.client import MemgraphClient
from f1graph.graph.explore import Exploration, explore
from f1graph.graph.queries import GraphQueryService
from f1graph.graph.resolver import EntityResolver
from f1graph.models import (
    AskRequest,
    AskResponse,
    ExampleQuestion,
    HealthStatus,
    SchemaSummary,
)
from f1graph.rag.store import FastEmbedder, VectorStore
from f1graph.tools.registry import ToolRegistry

EXAMPLE_QUESTIONS: list[ExampleQuestion] = [
    ExampleQuestion(
        category="Classificação e Corrida",
        question="Quem fez a pole position e quem venceu o GP de Mônaco de 2024?",
        expected_tools=["resultado_corrida"],
    ),
    ExampleQuestion(
        category="Confronto Direto (Grafo)",
        question=(
            "Compare Ayrton Senna e Alain Prost nas corridas em comum e diga quando foram "
            "companheiros de equipe."
        ),
        expected_tools=["comparar_pilotos"],
    ),
    ExampleQuestion(
        category="Companheiros e Temporada",
        question=(
            "Quem foram os companheiros de equipe do Max Verstappen em 2016 e por quais "
            "equipes ele correu naquele ano?"
        ),
        expected_tools=["desempenho_piloto"],
    ),
    ExampleQuestion(
        category="Campeonato Oficial",
        question="Como ficou o top 5 do campeonato de pilotos e construtores em 2021?",
        expected_tools=["classificacao_temporada"],
    ),
    ExampleQuestion(
        category="Ranking no Grafo",
        question="Quais pilotos têm mais pole positions em Mônaco?",
        expected_tools=["ranking"],
    ),
    ExampleQuestion(
        category="Híbrido (RAG Vetorial + Grafo)",
        question="Como funciona o DRS e quais pilotos mais venceram em Monza?",
        expected_tools=["buscar_regras_f1", "ranking"],
    ),
]


@dataclass
class AppContainer:
    settings: Settings
    memgraph: MemgraphClient
    graph: GraphQueryService
    rag: VectorStore
    registry: ToolRegistry
    agent: F1Agent

    def close(self) -> None:
        self.memgraph.close()
        if hasattr(self.agent, "close"):
            self.agent.close()


def build_container(settings: Settings | None = None) -> AppContainer:
    cfg = settings or get_settings()
    memgraph = MemgraphClient(
        uri=cfg.memgraph_uri,
        user=cfg.memgraph_user,
        password=cfg.memgraph_password,
    )
    resolver = EntityResolver.from_memgraph(memgraph)
    graph = GraphQueryService(memgraph, resolver)
    embedder = FastEmbedder(model_name=cfg.embedding_model)
    rag = VectorStore.load(cfg.vectorstore_dir, embedder)
    registry = ToolRegistry(graph=graph, rag=rag)
    agent = F1Agent(
        registry=registry,
        model=cfg.llm_model,
        base_url=cfg.llm_base_url,
        api_key=cfg.llm_api_key,
        temperature=cfg.llm_temperature,
        max_steps=cfg.agent_max_steps,
        num_ctx=cfg.llm_num_ctx,
    )
    return AppContainer(
        settings=cfg,
        memgraph=memgraph,
        graph=graph,
        rag=rag,
        registry=registry,
        agent=agent,
    )


def create_app(container: AppContainer | None = None) -> FastAPI:
    cfg = container.settings if container else get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if container is not None:
            application.state.container = container
            yield
        else:
            built = build_container(cfg)
            application.state.container = built
            try:
                yield
            finally:
                built.close()

    application = FastAPI(
        title="F1Graph API",
        description=(
            "Backend do sistema especialista híbrido em Fórmula 1 com Knowledge Graph "
            "(Memgraph), ferramentas GraphRAG parametrizadas e RAG vetorial."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_container() -> AppContainer:
        return application.state.container

    @application.get("/api/health", response_model=HealthStatus)
    def health() -> HealthStatus:
        c = _get_container()
        mg_ok = c.memgraph.ping()
        rag_ok = c.rag.size > 0
        return HealthStatus(
            status="ok" if (mg_ok and rag_ok) else "degraded",
            memgraph=mg_ok,
            vectorstore=rag_ok,
            llm_model=c.settings.llm_model,
            llm_base_url=c.settings.llm_base_url,
        )

    @application.get("/api/schema", response_model=SchemaSummary)
    def schema() -> SchemaSummary:
        c = _get_container()
        return c.graph.get_schema_summary()

    @application.get("/api/examples", response_model=list[ExampleQuestion])
    def examples() -> list[ExampleQuestion]:
        return EXAMPLE_QUESTIONS

    @application.get("/api/tools")
    def list_tools() -> list[dict]:
        c = _get_container()
        return c.registry.openai_tools()

    @application.post("/api/explore")
    def explore_row(payload: Exploration) -> dict:
        c = _get_container()
        try:
            return explore(payload, c.registry, c.memgraph)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.post("/api/ask", response_model=AskResponse)
    def ask(payload: AskRequest) -> AskResponse:
        c = _get_container()
        try:
            return c.agent.ask(payload.question, payload.history)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Falha ao consultar o modelo '{c.settings.llm_model}' em "
                    f"{c.settings.llm_base_url}: {exc}"
                ),
            ) from exc

    @application.post("/api/ask/stream")
    def stream(payload: AskRequest) -> StreamingResponse:
        def events() -> Iterator[bytes]:
            encoder = TypeAdapter(dict)
            try:
                for event in _get_container().agent.stream(payload.question, payload.history):
                    if isinstance(event, AskResponse):
                        event = {"type": "done", "response": event}
                    yield b"data: " + encoder.dump_json(event) + b"\n\n"
            except Exception:
                logging.exception("Falha ao consultar o agente")
                yield b'data: {"type":"error"}\n\n'

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    frontend = PROJECT_ROOT / "frontend" / "dist"
    if frontend.is_dir():
        from fastapi.staticfiles import StaticFiles

        application.mount("/", StaticFiles(directory=frontend, html=True))

    return application


app = create_app()
