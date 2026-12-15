from typing import Any, Literal

from pydantic import BaseModel, Field

EntityLabel = Literal["Piloto", "Equipe", "Circuito", "Motor", "GrandePremio"]


class CypherTrace(BaseModel):
    tool: str
    query: str
    params: dict[str, Any] = Field(default_factory=dict)
    row_count: int = 0
    rows: list[dict[str, Any]] = Field(default_factory=list)


class VectorChunk(BaseModel):
    doc_id: str
    title: str
    section: str
    source: str
    content: str
    score: float


class VectorSearch(BaseModel):
    query: str
    embedding_model: str
    top_k: int


class ToolCallTrace(BaseModel):
    search: VectorSearch | None = None
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    summary: str = ""
    data: Any = None


class ToolResult(BaseModel):
    search: VectorSearch | None = None
    ok: bool = True
    data: Any = None
    error: str | None = None
    cypher_traces: list[CypherTrace] = Field(default_factory=list)
    vector_chunks: list[VectorChunk] = Field(default_factory=list)


class Turn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    answer: str = Field(min_length=1, max_length=4000)


class AskRequest(BaseModel):
    history: list[Turn] = Field(default_factory=list, max_length=4)
    question: str = Field(..., min_length=3, max_length=1000)


class AskResponse(BaseModel):
    question: str
    answer: str
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    cypher_queries: list[CypherTrace] = Field(default_factory=list)
    vector_chunks: list[VectorChunk] = Field(default_factory=list)
    model: str
    latency_ms: int
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tokens_per_s: float | None = None


class SchemaSummary(BaseModel):
    nodes: dict[str, int]
    relationships: dict[str, int]
    seasons_range: tuple[int, int] | None = None


class HealthStatus(BaseModel):
    status: Literal["ok", "degraded"]
    memgraph: bool
    vectorstore: bool
    llm_model: str
    llm_base_url: str


class ExampleQuestion(BaseModel):
    category: str
    question: str
    expected_tools: list[str]
