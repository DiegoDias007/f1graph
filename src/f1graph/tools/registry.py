from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from f1graph.graph.queries import GraphQueryService
from f1graph.models import EntityLabel, ToolResult, VectorSearch
from f1graph.rag.store import VectorStore


class PerfilEntidadeArgs(BaseModel):
    nome: str = Field(..., description="Nome do piloto, equipe, circuito, motor ou Grande Prêmio.")
    tipo: EntityLabel | None = Field(
        default=None,
        description=(
            "Tipo opcional da entidade: Piloto, Equipe, Circuito, Motor ou GrandePremio."
        ),
    )


class ResultadoCorridaArgs(BaseModel):
    ano: int = Field(..., ge=1950, le=2030, description="Ano da temporada.")
    gp_ou_circuito: str = Field(
        ..., description="Nome do GP ou circuito (ex.: Mônaco, Interlagos, Silverstone, Spa)."
    )


class ClassificacaoTemporadaArgs(BaseModel):
    ano: int = Field(..., ge=1950, le=2030, description="Ano da temporada.")
    tipo: Literal["pilotos", "equipes", "ambos"] = Field(
        default="ambos",
        description="Classificação desejada: pilotos, equipes ou ambos.",
    )


class GridTemporadaArgs(BaseModel):
    ano: int = Field(..., ge=1950, le=2030, description="Ano da temporada.")
    equipe: str | None = Field(
        default=None, description="Filtrar o grid por uma equipe específica."
    )


class DesempenhoPilotoArgs(BaseModel):
    piloto: str = Field(..., description="Nome do piloto.")
    equipe: str | None = Field(default=None, description="Filtrar por equipe.")
    circuito: str | None = Field(default=None, description="Filtrar por circuito.")
    ano: int | None = Field(default=None, ge=1950, le=2030, description="Filtrar por ano.")
    limite_corridas: int = Field(
        default=5,
        ge=0,
        le=25,
        description=(
            "Quantidade de corridas individuais recentes a listar (padrão 5; use até 25 quando "
            "a pergunta pedir a lista completa de corridas de uma temporada)."
        ),
    )


class CompararPilotosArgs(BaseModel):
    piloto_a: str = Field(..., description="Nome do primeiro piloto.")
    piloto_b: str = Field(..., description="Nome do segundo piloto.")
    ano: int | None = Field(
        default=None, ge=1950, le=2030, description="Ano específico para limitar o confronto."
    )


class RankingArgs(BaseModel):
    alvo: Literal["pilotos", "equipes", "motores"] = Field(
        ..., description="Quem ranquear: pilotos, equipes ou motores."
    )
    metrica: Literal["vitorias", "podios", "poles", "titulos"] = Field(
        ..., description="Métrica do ranking: vitorias, podios, poles ou titulos."
    )
    circuito: str | None = Field(default=None, description="Filtrar por circuito.")
    equipe: str | None = Field(default=None, description="Filtrar por equipe.")
    ano: int | None = Field(default=None, ge=1950, le=2030, description="Filtrar por ano.")


class BuscarRegrasF1Args(BaseModel):
    pergunta: str = Field(
        ...,
        description=("Pergunta conceitual sobre regras da F1, DRS, pneus, pontuação ou circuitos."),
    )


class _ToolSpec:
    def __init__(
        self,
        name: str,
        description: str,
        args_model: type[BaseModel],
        handler: Callable[[BaseModel], ToolResult],
    ) -> None:
        self.name = name
        self.description = description
        self.args_model = args_model
        self.handler = handler

    def openai_schema(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


class ToolRegistry:
    """Registry and Pydantic boundary validator for the 8 F1Graph agent tools."""

    def __init__(self, graph: GraphQueryService, rag: VectorStore) -> None:
        self._graph = graph
        self._rag = rag
        self._specs: dict[str, _ToolSpec] = {
            "perfil_entidade": _ToolSpec(
                name="perfil_entidade",
                description=(
                    "Retorna o perfil completo no grafo de um piloto, equipe, circuito ou motor "
                    "(títulos, equipes, companheiros, motores e maiores vencedores)."
                ),
                args_model=PerfilEntidadeArgs,
                handler=lambda a: self._graph.perfil_entidade(**a.model_dump()),
            ),
            "resultado_corrida": _ToolSpec(
                name="resultado_corrida",
                description=(
                    "Retorna o resultado completo de um Grande Prêmio específico: pódio, "
                    "pole position oficial, quem largou em 1º no grid, melhor tempo e top 10."
                ),
                args_model=ResultadoCorridaArgs,
                handler=lambda a: self._graph.resultado_corrida(**a.model_dump()),
            ),
            "classificacao_temporada": _ToolSpec(
                name="classificacao_temporada",
                description=(
                    "Retorna a tabela final oficial do campeonato de pilotos e/ou construtores "
                    "de uma temporada."
                ),
                args_model=ClassificacaoTemporadaArgs,
                handler=lambda a: self._graph.classificacao_temporada(**a.model_dump()),
            ),
            "grid_temporada": _ToolSpec(
                name="grid_temporada",
                description=(
                    "Retorna todos os pilotos e equipes que disputaram uma temporada, "
                    "incluindo trocas de equipe e intervalos de etapas, com filtro opcional "
                    "por equipe."
                ),
                args_model=GridTemporadaArgs,
                handler=lambda a: self._graph.grid_temporada(**a.model_dump()),
            ),
            "desempenho_piloto": _ToolSpec(
                name="desempenho_piloto",
                description=(
                    "Retorna estatísticas, corridas e companheiros de equipe de um piloto, "
                    "com filtros opcionais de equipe, circuito e ano."
                ),
                args_model=DesempenhoPilotoArgs,
                handler=lambda a: self._graph.desempenho_piloto(**a.model_dump()),
            ),
            "comparar_pilotos": _ToolSpec(
                name="comparar_pilotos",
                description=(
                    "Faz o confronto direto (head-to-head) entre dois pilotos nas corridas em "
                    "comum: corrida, classificação, vitórias, pódios, poles, pontos e se foram "
                    "companheiros."
                ),
                args_model=CompararPilotosArgs,
                handler=lambda a: self._graph.comparar_pilotos(**a.model_dump()),
            ),
            "ranking": _ToolSpec(
                name="ranking",
                description=(
                    "Retorna o top 10 de pilotos, equipes ou motores por vitórias, pódios, "
                    "poles ou títulos, com filtros opcionais de circuito, equipe e ano."
                ),
                args_model=RankingArgs,
                handler=lambda a: self._graph.ranking(**a.model_dump()),
            ),
            "buscar_regras_f1": _ToolSpec(
                name="buscar_regras_f1",
                description=(
                    "Busca na base vetorial de regras e conceitos da Fórmula 1: DRS, pneus, "
                    "sistema de pontuação, classificação, Sprint, Safety Car, punições e circuitos."
                ),
                args_model=BuscarRegrasF1Args,
                handler=self._handle_rag,
            ),
        }

    def _handle_rag(self, args: BaseModel) -> ToolResult:
        assert isinstance(args, BuscarRegrasF1Args)
        search = VectorSearch(
            query=args.pergunta, embedding_model=self._rag.embedding_model, top_k=3
        )
        chunks = self._rag.search(search.query, top_k=search.top_k)
        return ToolResult(
            ok=True,
            data=[
                {
                    "documento": c.doc_id,
                    "titulo": c.title,
                    "secao": c.section,
                    "fonte": c.source,
                    "trecho": c.content,
                    "score": c.score,
                }
                for c in chunks
            ],
            search=search,
            vector_chunks=chunks,
        )

    def openai_tools(self) -> list[dict[str, Any]]:
        return [spec.openai_schema() for spec in self._specs.values()]

    def tool_names(self) -> list[str]:
        return list(self._specs.keys())

    def execute(self, name: str, raw_arguments: dict[str, Any]) -> ToolResult:
        spec = self._specs.get(name)
        if spec is None:
            return ToolResult(
                ok=False,
                error=f"Ferramenta desconhecida: '{name}'. Disponíveis: {', '.join(self._specs)}.",
            )
        try:
            validated = spec.args_model.model_validate(raw_arguments)
        except ValidationError as exc:
            return ToolResult(ok=False, error=f"Argumentos inválidos para '{name}': {exc}")

        return spec.handler(validated)
