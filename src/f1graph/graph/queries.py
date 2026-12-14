from __future__ import annotations

from textwrap import dedent
from typing import Any, Literal

from f1graph.graph.client import MemgraphClient
from f1graph.graph.resolver import EntityResolver, normalize_text
from f1graph.models import CypherTrace, EntityLabel, SchemaSummary, ToolResult


class GraphQueryService:
    """Parameterized Cypher queries backing the 6 graph tools."""

    def __init__(self, client: MemgraphClient, resolver: EntityResolver) -> None:
        self._client = client
        self._resolver = resolver

    def _run(
        self,
        tool: str,
        cypher: str,
        params: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], CypherTrace]:
        clean_cypher = "\n".join(line.rstrip() for line in dedent(cypher).strip().splitlines())
        rows = self._client.query(clean_cypher, params or {})
        trace = CypherTrace(
            tool=tool,
            query=clean_cypher,
            params=params or {},
            row_count=len(rows),
            rows=rows,
        )
        return rows, trace

    def _not_found(
        self, query: str, label: EntityLabel | None, suggestions: tuple[str, ...]
    ) -> ToolResult:
        hint = f" Sugestoes: {', '.join(suggestions)}." if suggestions else ""
        alvo = label or "entidade"
        return ToolResult(ok=False, error=f"Nao encontrei {alvo} para '{query}'.{hint}")

    def get_schema_summary(self) -> SchemaSummary:
        node_rows = self._client.query(
            "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS total ORDER BY total DESC"
        )
        rel_rows = self._client.query(
            "MATCH ()-[r]->() RETURN type(r) AS rel, count(r) AS total ORDER BY total DESC"
        )
        season_rows = self._client.query(
            "MATCH (t:Temporada) RETURN min(t.ano) AS inicio, max(t.ano) AS fim"
        )
        seasons_range = None
        if season_rows and season_rows[0].get("inicio") is not None:
            seasons_range = (int(season_rows[0]["inicio"]), int(season_rows[0]["fim"]))

        return SchemaSummary(
            nodes={str(r["label"]): int(r["total"]) for r in node_rows if r.get("label")},
            relationships={str(r["rel"]): int(r["total"]) for r in rel_rows if r.get("rel")},
            seasons_range=seasons_range,
        )

    # 1. perfil_entidade
    def perfil_entidade(self, nome: str, tipo: EntityLabel | None = None) -> ToolResult:
        res = self._resolver.resolve(nome, label=tipo)
        if res.entity is None:
            return self._not_found(nome, tipo, res.suggestions)

        ent = res.entity
        traces: list[CypherTrace] = []

        if ent.label == "Piloto":
            stats_rows, t1 = self._run(
                "perfil_entidade",
                """
                MATCH (p:Piloto {id: $id})
                OPTIONAL MATCH (p)-[:OBTEVE]->(r:Resultado)
                RETURN p.nome AS nome,
                       p.nacionalidade AS nacionalidade,
                       p.data_nascimento AS data_nascimento,
                       count(r) AS corridas,
                       sum(CASE WHEN r.posicao = 1 THEN 1 ELSE 0 END) AS vitorias,
                       sum(
                           CASE WHEN r.posicao IS NOT NULL AND r.posicao <= 3 THEN 1 ELSE 0 END
                       ) AS podios,
                       sum(CASE WHEN r.pole_position = true THEN 1 ELSE 0 END) AS poles,
                       sum(coalesce(r.pontos, 0.0)) AS pontos_corridas
                """,
                {"id": ent.id},
            )
            titles_rows, t2 = self._run(
                "perfil_entidade",
                """
                MATCH (p:Piloto {id: $id})-[c:CLASSIFICOU_EM {campeao: true}]->(t:Temporada)
                RETURN t.ano AS ano ORDER BY ano
                """,
                {"id": ent.id},
            )
            teams_rows, t3 = self._run(
                "perfil_entidade",
                """
                MATCH (p:Piloto {id: $id})-[cp:CORREU_POR]->(e:Equipe)
                RETURN e.nome AS equipe, cp.ano AS ano, cp.etapa_inicio AS etapa_inicio,
                       cp.etapa_fim AS etapa_fim, cp.corridas AS corridas
                ORDER BY cp.ano, cp.etapa_inicio
                """,
                {"id": ent.id},
            )
            teammates_rows, t4 = self._run(
                "perfil_entidade",
                """
                MATCH (p:Piloto {id: $id})-[c:COMPANHEIRO_DE]-(outro:Piloto)
                RETURN outro.nome AS companheiro, c.equipe AS equipe, c.ano AS ano,
                       c.etapa_inicio AS etapa_inicio,
                       c.etapa_fim AS etapa_fim,
                       c.corridas AS corridas
                ORDER BY c.ano, c.etapa_inicio
                """,
                {"id": ent.id},
            )
            traces.extend([t1, t2, t3, t4])
            data = {
                "tipo": "Piloto",
                **(stats_rows[0] if stats_rows else {}),
                "titulos_mundiais": [r["ano"] for r in titles_rows],
                "total_titulos": len(titles_rows),
                "equipes_por_temporada": teams_rows,
                "companheiros_de_equipe": teammates_rows[:30],
            }
            return ToolResult(ok=True, data=data, cypher_traces=traces)

        if ent.label == "Equipe":
            stats_rows, t1 = self._run(
                "perfil_entidade",
                """
                MATCH (e:Equipe {id: $id})
                OPTIONAL MATCH (r:Resultado)-[:PELA_EQUIPE]->(e)
                RETURN e.nome AS nome,
                       e.nome_completo AS nome_completo,
                       e.nacionalidade AS nacionalidade,
                       count(r) AS participacoes,
                       sum(CASE WHEN r.posicao = 1 THEN 1 ELSE 0 END) AS vitorias,
                       sum(
                           CASE WHEN r.posicao IS NOT NULL AND r.posicao <= 3 THEN 1 ELSE 0 END
                       ) AS podios,
                       sum(CASE WHEN r.pole_position = true THEN 1 ELSE 0 END) AS poles
                """,
                {"id": ent.id},
            )
            titles_rows, t2 = self._run(
                "perfil_entidade",
                """
                MATCH (e:Equipe {id: $id})-[c:CLASSIFICOU_EM {campeao: true}]->(t:Temporada)
                RETURN DISTINCT t.ano AS ano ORDER BY ano
                """,
                {"id": ent.id},
            )
            drivers_rows, t3 = self._run(
                "perfil_entidade",
                """
                MATCH (p:Piloto)-[:OBTEVE]->(r:Resultado)-[:PELA_EQUIPE]->(e:Equipe {id: $id})
                RETURN p.nome AS piloto,
                       count(r) AS corridas,
                       sum(CASE WHEN r.posicao = 1 THEN 1 ELSE 0 END) AS vitorias
                ORDER BY vitorias DESC, corridas DESC
                LIMIT 10
                """,
                {"id": ent.id},
            )
            motors_rows, t4 = self._run(
                "perfil_entidade",
                """
                MATCH (r:Resultado)-[:PELA_EQUIPE]->(e:Equipe {id: $id})
                MATCH (r)-[:COM_MOTOR]->(m:Motor)
                RETURN m.nome AS motor, count(r) AS participacoes
                ORDER BY participacoes DESC
                LIMIT 8
                """,
                {"id": ent.id},
            )
            traces.extend([t1, t2, t3, t4])
            data = {
                "tipo": "Equipe",
                **(stats_rows[0] if stats_rows else {}),
                "titulos_construtores": [r["ano"] for r in titles_rows],
                "total_titulos": len(titles_rows),
                "principais_pilotos": drivers_rows,
                "motores_utilizados": motors_rows,
            }
            return ToolResult(ok=True, data=data, cypher_traces=traces)

        if ent.label == "Circuito":
            info_rows, t1 = self._run(
                "perfil_entidade",
                """
                MATCH (c:Circuito {id: $id})
                OPTIONAL MATCH (race:Corrida)-[:DISPUTADA_EM]->(c)
                RETURN c.nome AS nome, c.nome_completo AS nome_completo, c.cidade AS cidade,
                       c.pais AS pais, c.tipo AS tipo, c.comprimento_km AS comprimento_km,
                       count(race) AS total_corridas,
                       min(race.ano) AS primeiro_ano,
                       max(race.ano) AS ultimo_ano
                """,
                {"id": ent.id},
            )
            winners_rows, t2 = self._run(
                "perfil_entidade",
                """
                MATCH (p:Piloto)-[:OBTEVE]->(r:Resultado {posicao: 1})-[:NA_CORRIDA]->(race:Corrida)
                MATCH (race)-[:DISPUTADA_EM]->(c:Circuito {id: $id})
                RETURN p.nome AS piloto, count(r) AS vitorias
                ORDER BY vitorias DESC, piloto ASC
                LIMIT 8
                """,
                {"id": ent.id},
            )
            traces.extend([t1, t2])
            data = {
                "tipo": "Circuito",
                **(info_rows[0] if info_rows else {}),
                "maiores_vencedores": winners_rows,
            }
            return ToolResult(ok=True, data=data, cypher_traces=traces)

        # Motor
        info_rows, t1 = self._run(
            "perfil_entidade",
            """
            MATCH (m:Motor {id: $id})
            OPTIONAL MATCH (r:Resultado)-[:COM_MOTOR]->(m)
            RETURN m.nome AS nome, m.nacionalidade AS nacionalidade,
                   count(r) AS participacoes,
                   sum(CASE WHEN r.posicao = 1 THEN 1 ELSE 0 END) AS vitorias,
                   sum(CASE WHEN r.pole_position = true THEN 1 ELSE 0 END) AS poles
            """,
            {"id": ent.id},
        )
        teams_rows, t2 = self._run(
            "perfil_entidade",
            """
            MATCH (r:Resultado)-[:COM_MOTOR]->(m:Motor {id: $id})
            MATCH (r)-[:PELA_EQUIPE]->(e:Equipe)
            RETURN e.nome AS equipe,
                   sum(CASE WHEN r.posicao = 1 THEN 1 ELSE 0 END) AS vitorias,
                   count(r) AS participacoes
            ORDER BY vitorias DESC, participacoes DESC
            LIMIT 8
            """,
            {"id": ent.id},
        )
        traces.extend([t1, t2])
        data = {
            "tipo": "Motor",
            **(info_rows[0] if info_rows else {}),
            "principais_equipes": teams_rows,
        }
        return ToolResult(ok=True, data=data, cypher_traces=traces)

    # 2. resultado_corrida
    def resultado_corrida(self, ano: int, gp_ou_circuito: str) -> ToolResult:
        traces: list[CypherTrace] = []
        races_rows, t1 = self._run(
            "resultado_corrida",
            """
            MATCH (race:Corrida {ano: $ano})-[:DISPUTADA_EM]->(c:Circuito)
            RETURN race.id AS id, race.nome AS nome, race.nome_oficial AS nome_oficial,
                   race.etapa AS etapa, race.data AS data, race.voltas AS voltas,
                   c.id AS circuit_id, c.nome AS circuito, c.cidade AS cidade, c.pais AS pais
            ORDER BY race.etapa
            """,
            {"ano": ano},
        )
        traces.append(t1)

        if not races_rows:
            return ToolResult(
                ok=False,
                error=f"Nenhuma corrida encontrada para a temporada {ano}.",
                cypher_traces=traces,
            )

        circuit_match = self._resolver.resolve(gp_ou_circuito, label="Circuito", min_score=80.0)
        norm_query = normalize_text(gp_ou_circuito)
        selected: dict[str, Any] | None = None

        if circuit_match.entity is not None:
            for row in races_rows:
                if row["circuit_id"] == circuit_match.entity.id:
                    selected = row
                    break

        if selected is None:
            for row in races_rows:
                haystack = normalize_text(
                    f"{row['nome']} {row['nome_oficial']} {row['circuito']} "
                    f"{row['cidade'] or ''} {row['pais'] or ''}"
                )
                if norm_query in haystack:
                    selected = row
                    break

        if selected is None:
            options = [f"{r['nome']} ({r['circuito']})" for r in races_rows[:10]]
            return ToolResult(
                ok=False,
                error=(
                    f"Nao encontrei '{gp_ou_circuito}' na temporada {ano}. "
                    f"Corridas disponiveis: {', '.join(options)}."
                ),
                cypher_traces=traces,
            )

        res_rows, t2 = self._run(
            "resultado_corrida",
            """
            MATCH (p:Piloto)-[:OBTEVE]->(r:Resultado)-[:NA_CORRIDA]->(race:Corrida {id: $race_id})
            MATCH (r)-[:PELA_EQUIPE]->(e:Equipe)
            OPTIONAL MATCH (r)-[:COM_MOTOR]->(m:Motor)
            RETURN p.nome AS piloto, e.nome AS equipe, m.nome AS motor,
                   r.posicao AS posicao, r.posicao_texto AS posicao_texto,
                   r.grid AS grid, r.posicao_classificacao AS posicao_classificacao,
                   r.pole_position AS pole_position, r.tempo_classificacao AS tempo_classificacao,
                   r.pontos AS pontos, r.status AS status, r.volta_mais_rapida AS volta_mais_rapida
            ORDER BY CASE WHEN r.posicao IS NULL THEN 999 ELSE r.posicao END, r.grid
            """,
            {"race_id": selected["id"]},
        )
        traces.append(t2)

        pole_official = next(
            (r for r in res_rows if r.get("pole_position") or r.get("posicao_classificacao") == 1),
            None,
        )
        started_p1 = next((r for r in res_rows if r.get("grid") == 1), None)
        fastest = next((r for r in res_rows if r.get("volta_mais_rapida")), None)

        data = {
            "corrida": {
                "nome": selected["nome"],
                "ano": ano,
                "etapa": selected["etapa"],
                "data": selected["data"],
                "circuito": selected["circuito"],
                "pais": selected["pais"],
                "voltas": selected["voltas"],
            },
            "pole_position_oficial": (
                {
                    "piloto": pole_official["piloto"],
                    "equipe": pole_official["equipe"],
                    "tempo_classificacao": pole_official["tempo_classificacao"],
                    "grid_largada": pole_official["grid"],
                }
                if pole_official
                else None
            ),
            "largou_em_primeiro": (
                {
                    "piloto": started_p1["piloto"],
                    "equipe": started_p1["equipe"],
                    "posicao_classificacao": started_p1["posicao_classificacao"],
                }
                if started_p1
                else None
            ),
            "volta_mais_rapida": (
                {"piloto": fastest["piloto"], "equipe": fastest["equipe"]} if fastest else None
            ),
            "top_10": res_rows[:10],
        }
        return ToolResult(ok=True, data=data, cypher_traces=traces)

    # 3. classificacao_temporada
    def classificacao_temporada(
        self,
        ano: int,
        tipo: Literal["pilotos", "equipes", "ambos"] = "ambos",
    ) -> ToolResult:
        traces: list[CypherTrace] = []
        count_rows, t0 = self._run(
            "classificacao_temporada",
            "MATCH (race:Corrida {ano: $ano}) RETURN count(race) AS total_corridas",
            {"ano": ano},
        )
        traces.append(t0)
        total_corridas = int(count_rows[0]["total_corridas"]) if count_rows else 0
        if total_corridas == 0:
            return ToolResult(
                ok=False,
                error=f"Temporada {ano} nao encontrada no grafo.",
                cypher_traces=traces,
            )

        data: dict[str, Any] = {"ano": ano, "total_corridas": total_corridas}

        if tipo in ("pilotos", "ambos"):
            p_rows, t1 = self._run(
                "classificacao_temporada",
                """
                MATCH (p:Piloto)-[c:CLASSIFICOU_EM]->(t:Temporada {ano: $ano})
                RETURN c.posicao AS posicao,
                       p.nome AS piloto,
                       c.pontos AS pontos,
                       c.campeao AS campeao
                ORDER BY CASE WHEN c.posicao IS NULL THEN 999 ELSE c.posicao END
                LIMIT 10
                """,
                {"ano": ano},
            )
            traces.append(t1)
            data["pilotos"] = p_rows

        if tipo in ("equipes", "ambos"):
            e_rows, t2 = self._run(
                "classificacao_temporada",
                """
                MATCH (e:Equipe)-[c:CLASSIFICOU_EM]->(t:Temporada {ano: $ano})
                RETURN c.posicao AS posicao,
                       e.nome AS equipe,
                       c.pontos AS pontos,
                       c.campeao AS campeao
                ORDER BY CASE WHEN c.posicao IS NULL THEN 999 ELSE c.posicao END
                LIMIT 10
                """,
                {"ano": ano},
            )
            traces.append(t2)
            data["equipes"] = e_rows

        return ToolResult(ok=True, data=data, cypher_traces=traces)

    # 4. desempenho_piloto
    def desempenho_piloto(
        self,
        piloto: str,
        equipe: str | None = None,
        circuito: str | None = None,
        ano: int | None = None,
        limite_corridas: int = 5,
    ) -> ToolResult:
        p_res = self._resolver.resolve(piloto, label="Piloto")
        if p_res.entity is None:
            return self._not_found(piloto, "Piloto", p_res.suggestions)

        params: dict[str, Any] = {"driver_id": p_res.entity.id}
        filters: list[str] = []

        team_name: str | None = None
        if equipe:
            e_res = self._resolver.resolve(equipe, label="Equipe")
            if e_res.entity is None:
                return self._not_found(equipe, "Equipe", e_res.suggestions)
            params["team_id"] = e_res.entity.id
            team_name = e_res.entity.nome
            filters.append("e.id = $team_id")

        circuit_name: str | None = None
        if circuito:
            c_res = self._resolver.resolve(circuito, label="Circuito")
            if c_res.entity is None:
                return self._not_found(circuito, "Circuito", c_res.suggestions)
            params["circuit_id"] = c_res.entity.id
            circuit_name = c_res.entity.nome
            filters.append("c.id = $circuit_id")

        if ano is not None:
            params["ano"] = ano
            filters.append("race.ano = $ano")

        where_clause = f"WHERE {' AND '.join(filters)}" if filters else ""

        traces: list[CypherTrace] = []
        summary_rows, t1 = self._run(
            "desempenho_piloto",
            f"""
            MATCH (p:Piloto {{id: $driver_id}})-[:OBTEVE]->(r:Resultado)
            MATCH (r)-[:NA_CORRIDA]->(race:Corrida)
            MATCH (r)-[:PELA_EQUIPE]->(e:Equipe)
            MATCH (race)-[:DISPUTADA_EM]->(c:Circuito)
            {where_clause}
            RETURN count(r) AS corridas,
                   sum(CASE WHEN r.posicao = 1 THEN 1 ELSE 0 END) AS vitorias,
                   sum(
                       CASE WHEN r.posicao IS NOT NULL AND r.posicao <= 3 THEN 1 ELSE 0 END
                   ) AS podios,
                   sum(CASE WHEN r.pole_position = true THEN 1 ELSE 0 END) AS poles,
                   min(r.posicao) AS melhor_resultado,
                   sum(coalesce(r.pontos, 0.0)) AS pontos
            """,
            params,
        )
        traces.append(t1)

        races_rows: list[dict[str, Any]] = []
        if limite_corridas > 0:
            race_params = {**params, "limite_corridas": limite_corridas}
            races_rows, t2 = self._run(
                "desempenho_piloto",
                f"""
                MATCH (p:Piloto {{id: $driver_id}})-[:OBTEVE]->(r:Resultado)
                MATCH (r)-[:NA_CORRIDA]->(race:Corrida)
                MATCH (r)-[:PELA_EQUIPE]->(e:Equipe)
                MATCH (race)-[:DISPUTADA_EM]->(c:Circuito)
                {where_clause}
                RETURN race.ano AS ano, race.etapa AS etapa, race.nome AS corrida,
                       e.nome AS equipe, r.posicao_texto AS posicao,
                       r.grid AS grid, r.pontos AS pontos
                ORDER BY race.ano DESC, race.etapa DESC
                LIMIT $limite_corridas
                """,
                race_params,
            )
            traces.append(t2)

        tm_params: dict[str, Any] = {"driver_id": p_res.entity.id}
        tm_filters: list[str] = []
        if ano is not None:
            tm_params["ano"] = ano
            tm_filters.append("comp.ano = $ano")
        if team_name is not None:
            tm_params["team_name"] = team_name
            tm_filters.append("comp.equipe = $team_name")
        tm_where = f"WHERE {' AND '.join(tm_filters)}" if tm_filters else ""

        tm_rows, t3 = self._run(
            "desempenho_piloto",
            f"""
            MATCH (p:Piloto {{id: $driver_id}})-[comp:COMPANHEIRO_DE]-(outro:Piloto)
            {tm_where}
            RETURN outro.nome AS companheiro, comp.equipe AS equipe, comp.ano AS ano,
                   comp.etapa_inicio AS etapa_inicio, comp.etapa_fim AS etapa_fim,
                   comp.corridas AS corridas
            ORDER BY comp.ano DESC, comp.etapa_inicio ASC
            LIMIT 8
            """,
            tm_params,
        )
        traces.append(t3)

        data = {
            "piloto": p_res.entity.nome,
            "filtros": {"equipe": team_name, "circuito": circuit_name, "ano": ano},
            "resumo": summary_rows[0] if summary_rows else {},
            "companheiros": tm_rows,
            "corridas_amostra": races_rows,
        }
        return ToolResult(ok=True, data=data, cypher_traces=traces)

    # 5. comparar_pilotos (head-to-head)
    def comparar_pilotos(
        self,
        piloto_a: str,
        piloto_b: str,
        ano: int | None = None,
    ) -> ToolResult:
        res_a = self._resolver.resolve(piloto_a, label="Piloto")
        if res_a.entity is None:
            return self._not_found(piloto_a, "Piloto", res_a.suggestions)

        res_b = self._resolver.resolve(piloto_b, label="Piloto")
        if res_b.entity is None:
            return self._not_found(piloto_b, "Piloto", res_b.suggestions)

        params: dict[str, Any] = {"id_a": res_a.entity.id, "id_b": res_b.entity.id}
        ano_filter = ""
        tm_filter = ""
        if ano is not None:
            params["ano"] = ano
            ano_filter = "WHERE race.ano = $ano"
            tm_filter = "WHERE c.ano = $ano"

        traces: list[CypherTrace] = []
        h2h_rows, t1 = self._run(
            "comparar_pilotos",
            f"""
            MATCH (pa:Piloto {{id: $id_a}})-[:OBTEVE]->(ra:Resultado)-[:NA_CORRIDA]->(race:Corrida)
            MATCH (pb:Piloto {{id: $id_b}})-[:OBTEVE]->(rb:Resultado)-[:NA_CORRIDA]->(race)
            {ano_filter}
            RETURN count(race) AS corridas_em_comum,
                   min(race.ano) AS primeiro_ano,
                   max(race.ano) AS ultimo_ano,
                   sum(
                       CASE WHEN ra.posicao IS NOT NULL AND rb.posicao IS NOT NULL
                            AND ra.posicao < rb.posicao THEN 1 ELSE 0 END
                   ) AS a_frente_corrida,
                   sum(
                       CASE WHEN ra.posicao IS NOT NULL AND rb.posicao IS NOT NULL
                            AND rb.posicao < ra.posicao THEN 1 ELSE 0 END
                   ) AS b_frente_corrida,
                   sum(
                       CASE WHEN ra.posicao_classificacao IS NOT NULL
                            AND rb.posicao_classificacao IS NOT NULL
                            AND ra.posicao_classificacao < rb.posicao_classificacao
                            THEN 1 ELSE 0 END
                   ) AS a_frente_classificacao,
                   sum(
                       CASE WHEN ra.posicao_classificacao IS NOT NULL
                            AND rb.posicao_classificacao IS NOT NULL
                            AND rb.posicao_classificacao < ra.posicao_classificacao
                            THEN 1 ELSE 0 END
                   ) AS b_frente_classificacao,
                   sum(CASE WHEN ra.posicao = 1 THEN 1 ELSE 0 END) AS a_vitorias,
                   sum(CASE WHEN rb.posicao = 1 THEN 1 ELSE 0 END) AS b_vitorias,
                   sum(
                       CASE WHEN ra.posicao IS NOT NULL AND ra.posicao <= 3 THEN 1 ELSE 0 END
                   ) AS a_podios,
                   sum(
                       CASE WHEN rb.posicao IS NOT NULL AND rb.posicao <= 3 THEN 1 ELSE 0 END
                   ) AS b_podios,
                   sum(CASE WHEN ra.pole_position = true THEN 1 ELSE 0 END) AS a_poles,
                   sum(CASE WHEN rb.pole_position = true THEN 1 ELSE 0 END) AS b_poles,
                   sum(coalesce(ra.pontos, 0.0)) AS a_pontos,
                   sum(coalesce(rb.pontos, 0.0)) AS b_pontos
            """,
            params,
        )
        traces.append(t1)

        tm_rows, t2 = self._run(
            "comparar_pilotos",
            f"""
            MATCH (pa:Piloto {{id: $id_a}})-[c:COMPANHEIRO_DE]-(pb:Piloto {{id: $id_b}})
            {tm_filter}
            RETURN c.ano AS ano, c.equipe AS equipe,
                   c.etapa_inicio AS etapa_inicio, c.etapa_fim AS etapa_fim, c.corridas AS corridas
            ORDER BY c.ano, c.etapa_inicio
            """,
            params,
        )
        traces.append(t2)

        row = h2h_rows[0] if h2h_rows else {}
        data = {
            "piloto_a": res_a.entity.nome,
            "piloto_b": res_b.entity.nome,
            "filtro_ano": ano,
            "corridas_em_comum": row.get("corridas_em_comum", 0),
            "periodo": [row.get("primeiro_ano"), row.get("ultimo_ano")],
            "foram_companheiros_de_equipe": tm_rows,
            "confronto_direto": {
                "corrida": {
                    res_a.entity.nome: row.get("a_frente_corrida", 0),
                    res_b.entity.nome: row.get("b_frente_corrida", 0),
                },
                "classificacao": {
                    res_a.entity.nome: row.get("a_frente_classificacao", 0),
                    res_b.entity.nome: row.get("b_frente_classificacao", 0),
                },
            },
            "numeros_nas_corridas_em_comum": {
                res_a.entity.nome: {
                    "vitorias": row.get("a_vitorias", 0),
                    "podios": row.get("a_podios", 0),
                    "poles": row.get("a_poles", 0),
                    "pontos": row.get("a_pontos", 0.0),
                },
                res_b.entity.nome: {
                    "vitorias": row.get("b_vitorias", 0),
                    "podios": row.get("b_podios", 0),
                    "poles": row.get("b_poles", 0),
                    "pontos": row.get("b_pontos", 0.0),
                },
            },
        }
        return ToolResult(ok=True, data=data, cypher_traces=traces)

    # 6. ranking
    def ranking(
        self,
        alvo: Literal["pilotos", "equipes", "motores"],
        metrica: Literal["vitorias", "podios", "poles", "titulos"],
        circuito: str | None = None,
        equipe: str | None = None,
        ano: int | None = None,
    ) -> ToolResult:
        traces: list[CypherTrace] = []

        if metrica == "titulos":
            if alvo == "motores":
                return ToolResult(
                    ok=False,
                    error="Ranking de titulos esta disponivel para 'pilotos' ou 'equipes'.",
                )
            label = "Piloto" if alvo == "pilotos" else "Equipe"
            params: dict[str, Any] = {}
            where = "WHERE c.campeao = true"
            if ano is not None:
                params["ano"] = ano
                where += " AND t.ano = $ano"

            rows, t1 = self._run(
                "ranking",
                f"""
                MATCH (x:{label})-[c:CLASSIFICOU_EM]->(t:Temporada)
                {where}
                RETURN x.nome AS nome, count(DISTINCT t.ano) AS total
                ORDER BY total DESC, nome ASC
                LIMIT 10
                """,
                params,
            )
            traces.append(t1)
            return ToolResult(
                ok=True,
                data={"alvo": alvo, "metrica": metrica, "ranking": rows},
                cypher_traces=traces,
            )

        params = {}
        conditions: list[str] = []

        if metrica == "vitorias":
            conditions.append("r.posicao = 1")
        elif metrica == "podios":
            conditions.append("r.posicao IS NOT NULL AND r.posicao <= 3")
        elif metrica == "poles":
            conditions.append("r.pole_position = true")

        if circuito:
            c_res = self._resolver.resolve(circuito, label="Circuito")
            if c_res.entity is None:
                return self._not_found(circuito, "Circuito", c_res.suggestions)
            params["circuit_id"] = c_res.entity.id
            conditions.append("c.id = $circuit_id")

        if equipe:
            e_res = self._resolver.resolve(equipe, label="Equipe")
            if e_res.entity is None:
                return self._not_found(equipe, "Equipe", e_res.suggestions)
            params["team_id"] = e_res.entity.id
            conditions.append("e.id = $team_id")

        if ano is not None:
            params["ano"] = ano
            conditions.append("race.ano = $ano")

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        if alvo == "pilotos":
            target_expr = "p.nome"
            match_extra = "MATCH (p:Piloto)-[:OBTEVE]->(r)"
        elif alvo == "equipes":
            target_expr = "e.nome"
            match_extra = ""
        else:
            target_expr = "m.nome"
            match_extra = "MATCH (r)-[:COM_MOTOR]->(m:Motor)"

        rows, t1 = self._run(
            "ranking",
            f"""
            MATCH (r:Resultado)-[:NA_CORRIDA]->(race:Corrida)-[:DISPUTADA_EM]->(c:Circuito)
            MATCH (r)-[:PELA_EQUIPE]->(e:Equipe)
            {match_extra}
            {where_clause}
            RETURN {target_expr} AS nome, count(r) AS total
            ORDER BY total DESC, nome ASC
            LIMIT 10
            """,
            params,
        )
        traces.append(t1)

        return ToolResult(
            ok=True,
            data={
                "alvo": alvo,
                "metrica": metrica,
                "filtros": {"circuito": circuito, "equipe": equipe, "ano": ano},
                "ranking": rows,
            },
            cypher_traces=traces,
        )
