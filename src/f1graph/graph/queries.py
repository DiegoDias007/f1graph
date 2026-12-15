from __future__ import annotations

from typing import Any, Literal

from f1graph.graph.client import MemgraphClient
from f1graph.graph.resolver import EntityResolver, normalize_text
from f1graph.models import CypherTrace, EntityLabel, SchemaSummary, ToolResult


def _compact_race_row(row: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    has_pos = row.get("posicao") is not None
    grid = row.get("grid")
    for key, value in row.items():
        if value is None or value is False:
            continue
        if key in ("categoria_status", "motor", "tempo_classificacao"):
            continue
        if key == "posicao_texto" and has_pos:
            continue
        if key == "status" and value == "Completou":
            continue
        if key == "pontos" and value == 0:
            continue
        if key == "posicao_classificacao" and value == grid:
            continue
        compact[key] = value
    return compact


def _compact_sprint_row(row: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for key, value in row.items():
        if value is None:
            continue
        if key == "status" and value == "Completou":
            continue
        if key == "pontos" and value == 0:
            continue
        compact[key] = value
    return compact


class GraphQueryService:
    """Parameterized Cypher queries backing the 7 graph tools."""

    def __init__(self, client: MemgraphClient, resolver: EntityResolver) -> None:
        self._client = client
        self._resolver = resolver

    def _run(
        self,
        tool: str,
        cypher: str,
        params: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], CypherTrace]:
        clean_cypher = "\n".join(line.rstrip() for line in cypher.strip().splitlines())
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
        hint = f" Sugestões: {', '.join(suggestions)}." if suggestions else ""
        alvo = label or "entidade"
        return ToolResult(ok=False, error=f"Não encontrei {alvo} para '{query}'.{hint}")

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
                OPTIONAL MATCH (p)-[:OBTEVE]->(r:Resultado)-[:NA_CORRIDA]->(race:Corrida)
                RETURN p.nome AS nome,
                       p.nacionalidade AS nacionalidade,
                       p.data_nascimento AS data_nascimento,
                       count(
                           DISTINCT CASE WHEN r.largou = true THEN race.id ELSE NULL END
                       ) AS corridas,
                       count(
                           DISTINCT CASE WHEN r.posicao = 1 THEN race.id ELSE NULL END
                       ) AS vitorias,
                       count(
                           DISTINCT CASE WHEN r.posicao IS NOT NULL AND r.posicao <= 3
                                         THEN race.id ELSE NULL END
                       ) AS podios,
                       count(
                           DISTINCT CASE WHEN r.pole_position = true THEN race.id ELSE NULL END
                       ) AS poles,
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
                MATCH (p:Piloto {id: $id})-[:TEVE_PASSAGEM]->(pa:Passagem)
                MATCH (pa)-[:PELA_EQUIPE]->(e:Equipe)
                MATCH (pa)-[:NA_TEMPORADA]->(t:Temporada)
                RETURN e.nome AS equipe, t.ano AS ano, pa.etapa_inicio AS etapa_inicio,
                       pa.etapa_fim AS etapa_fim, pa.corridas AS corridas
                ORDER BY t.ano, pa.etapa_inicio
                """,
                {"id": ent.id},
            )
            teammates_rows, t4 = self._run(
                "perfil_entidade",
                """
                MATCH (p:Piloto {id: $id})-[:TEVE_PASSAGEM]->(pa:Passagem)
                MATCH (pa)-[c:COMPANHEIRO_DE]-(pa2:Passagem)
                MATCH (outro:Piloto)-[:TEVE_PASSAGEM]->(pa2)
                MATCH (pa)-[:PELA_EQUIPE]->(e:Equipe)
                MATCH (pa)-[:NA_TEMPORADA]->(t:Temporada)
                RETURN outro.nome AS companheiro, e.nome AS equipe, t.ano AS ano,
                       c.etapa_inicio AS etapa_inicio,
                       c.etapa_fim AS etapa_fim,
                       c.corridas AS corridas
                ORDER BY t.ano, c.etapa_inicio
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
                "companheiros_de_equipe": teammates_rows,
            }
            return ToolResult(ok=True, data=data, cypher_traces=traces)

        if ent.label == "Equipe":
            stats_rows, t1 = self._run(
                "perfil_entidade",
                """
                MATCH (e:Equipe {id: $id})
                OPTIONAL MATCH (r:Resultado)-[:PELA_EQUIPE]->(e)
                OPTIONAL MATCH (r)-[:NA_CORRIDA]->(race:Corrida)
                RETURN e.nome AS nome,
                       e.nome_completo AS nome_completo,
                       e.nacionalidade AS nacionalidade,
                       count(
                           DISTINCT CASE WHEN r.largou = true THEN r.id ELSE NULL END
                       ) AS participacoes,
                       count(
                           DISTINCT CASE WHEN r.posicao = 1 THEN race.id ELSE NULL END
                       ) AS vitorias,
                       sum(
                           CASE WHEN r.posicao IS NOT NULL AND r.posicao <= 3 THEN 1 ELSE 0 END
                       ) AS podios,
                       count(
                           DISTINCT CASE WHEN r.pole_position = true THEN race.id ELSE NULL END
                       ) AS poles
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
                MATCH (r)-[:NA_CORRIDA]->(race:Corrida)
                WHERE r.largou = true
                RETURN p.nome AS piloto,
                       count(DISTINCT race.id) AS corridas,
                       count(
                           DISTINCT CASE WHEN r.posicao = 1 THEN race.id ELSE NULL END
                       ) AS vitorias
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
                WHERE r.largou = true
                RETURN m.nome AS motor, count(r) AS participacoes
                ORDER BY participacoes DESC
                LIMIT 8
                """,
                {"id": ent.id},
            )
            pred_rows, t5 = self._run(
                "perfil_entidade",
                """
                MATCH (e:Equipe {id: $id})-[rel:SUCEDEU*1..10]->(ant:Equipe)
                RETURN ant.nome AS equipe, size(rel) AS passos
                ORDER BY passos ASC
                """,
                {"id": ent.id},
            )
            succ_rows, t6 = self._run(
                "perfil_entidade",
                """
                MATCH (suc:Equipe)-[rel:SUCEDEU*1..10]->(e:Equipe {id: $id})
                RETURN suc.nome AS equipe, size(rel) AS passos
                ORDER BY passos ASC
                """,
                {"id": ent.id},
            )
            traces.extend([t1, t2, t3, t4, t5, t6])
            data = {
                "tipo": "Equipe",
                **(stats_rows[0] if stats_rows else {}),
                "titulos_construtores": [r["ano"] for r in titles_rows],
                "total_titulos": len(titles_rows),
                "principais_pilotos": drivers_rows,
                "motores_utilizados": motors_rows,
                "linhagem": {
                    "antecessoras": [r["equipe"] for r in pred_rows],
                    "sucessoras": [r["equipe"] for r in succ_rows],
                },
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
                RETURN p.nome AS piloto, count(DISTINCT race.id) AS vitorias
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

        if ent.label == "GrandePremio":
            info_rows, t1 = self._run(
                "perfil_entidade",
                """
                MATCH (gp:GrandePremio {id: $id})
                OPTIONAL MATCH (race:Corrida)-[:EDICAO_DE]->(gp)
                OPTIONAL MATCH (race)-[:DISPUTADA_EM]->(c:Circuito)
                RETURN gp.nome AS nome, gp.nome_completo AS nome_completo, gp.pais AS pais,
                       count(DISTINCT race.id) AS total_edicoes,
                       min(race.ano) AS primeiro_ano,
                       max(race.ano) AS ultimo_ano,
                       collect(DISTINCT c.nome) AS circuitos
                """,
                {"id": ent.id},
            )
            winners_rows, t2 = self._run(
                "perfil_entidade",
                """
                MATCH (p:Piloto)-[:OBTEVE]->(r:Resultado {posicao: 1})-[:NA_CORRIDA]->(race:Corrida)
                MATCH (race)-[:EDICAO_DE]->(gp:GrandePremio {id: $id})
                RETURN p.nome AS piloto, count(DISTINCT race.id) AS vitorias
                ORDER BY vitorias DESC, piloto ASC
                LIMIT 8
                """,
                {"id": ent.id},
            )
            traces.extend([t1, t2])
            data = {
                "tipo": "GrandePremio",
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
            OPTIONAL MATCH (r)-[:NA_CORRIDA]->(race:Corrida)
            RETURN m.nome AS nome, m.nacionalidade AS nacionalidade,
                   count(
                       DISTINCT CASE WHEN r.largou = true THEN r.id ELSE NULL END
                   ) AS participacoes,
                   count(
                       DISTINCT CASE WHEN r.posicao = 1 THEN race.id ELSE NULL END
                   ) AS vitorias,
                   count(
                       DISTINCT CASE WHEN r.pole_position = true THEN race.id ELSE NULL END
                   ) AS poles
            """,
            {"id": ent.id},
        )
        teams_rows, t2 = self._run(
            "perfil_entidade",
            """
            MATCH (r:Resultado)-[:COM_MOTOR]->(m:Motor {id: $id})
            MATCH (r)-[:PELA_EQUIPE]->(e:Equipe)
            MATCH (r)-[:NA_CORRIDA]->(race:Corrida)
            WHERE r.largou = true
            RETURN e.nome AS equipe,
                   count(DISTINCT CASE WHEN r.posicao = 1 THEN race.id ELSE NULL END) AS vitorias,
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
            MATCH (race:Corrida)-[:PERTENCE_A]->(t:Temporada {ano: $ano})
            MATCH (race)-[:DISPUTADA_EM]->(c:Circuito)
            MATCH (race)-[:EDICAO_DE]->(gp:GrandePremio)
            RETURN race.id AS id, race.nome AS nome, race.nome_oficial AS nome_oficial,
                   race.etapa AS etapa, race.data AS data, race.voltas AS voltas,
                   gp.id AS gp_id, gp.nome AS gp_nome,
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

        gp_match = self._resolver.resolve(gp_ou_circuito, label="GrandePremio", min_score=80.0)
        circuit_match = self._resolver.resolve(gp_ou_circuito, label="Circuito", min_score=80.0)
        norm_query = normalize_text(gp_ou_circuito)
        selected: dict[str, Any] | None = None

        if gp_match.entity is not None:
            for row in races_rows:
                if row["gp_id"] == gp_match.entity.id:
                    selected = row
                    break

        if selected is None and circuit_match.entity is not None:
            circuit_candidates = [
                row for row in races_rows if row["circuit_id"] == circuit_match.entity.id
            ]
            if len(circuit_candidates) == 1:
                selected = circuit_candidates[0]
            elif len(circuit_candidates) > 1:
                for row in circuit_candidates:
                    haystack = normalize_text(
                        f"{row['nome']} {row['nome_oficial']} {row['gp_nome']}"
                    )
                    if norm_query in haystack:
                        selected = row
                        break
                if selected is None:
                    selected = circuit_candidates[0]

        if selected is None:
            for row in races_rows:
                haystack = normalize_text(
                    f"{row['nome']} {row['nome_oficial']} {row['gp_nome']} "
                    f"{row['circuito']} {row['cidade'] or ''} {row['pais'] or ''}"
                )
                if norm_query in haystack:
                    selected = row
                    break

        if selected is None:
            options = [f"{r['nome']} ({r['circuito']})" for r in races_rows[:10]]
            return ToolResult(
                ok=False,
                error=(
                    f"Não encontrei '{gp_ou_circuito}' na temporada {ano}. "
                    f"Corridas disponíveis: {', '.join(options)}."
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
                   r.pontos AS pontos, r.status AS status,
                   r.categoria_status AS categoria_status,
                   r.motivo_abandono AS motivo_abandono,
                   r.volta_mais_rapida AS volta_mais_rapida
            ORDER BY CASE WHEN r.posicao IS NULL THEN 999 ELSE r.posicao END, r.grid
            """,
            {"race_id": selected["id"]},
        )
        traces.append(t2)

        sprint_rows, t3 = self._run(
            "resultado_corrida",
            """
            MATCH (p:Piloto)-[:OBTEVE_SPRINT]->(s:ResultadoSprint)
            MATCH (s)-[:NA_CORRIDA]->(race:Corrida {id: $race_id})
            MATCH (s)-[:PELA_EQUIPE]->(e:Equipe)
            RETURN p.nome AS piloto, e.nome AS equipe,
                   s.posicao AS posicao, s.pontos AS pontos, s.status AS status
            ORDER BY CASE WHEN s.posicao IS NULL THEN 999 ELSE s.posicao END
            """,
            {"race_id": selected["id"]},
        )
        if sprint_rows:
            traces.append(t3)

        pole_official = next((r for r in res_rows if r.get("pole_position")), None)
        fastest_qual = next((r for r in res_rows if r.get("posicao_classificacao") == 1), None)
        started_p1 = next((r for r in res_rows if r.get("grid") == 1), None)
        fastest = next((r for r in res_rows if r.get("volta_mais_rapida")), None)

        data: dict[str, Any] = {
            "corrida": {
                "nome": selected["nome"],
                "grande_premio": selected["gp_nome"],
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
            "resultados": [_compact_race_row(row) for row in res_rows],
        }
        if fastest_qual and (
            pole_official is None or fastest_qual["piloto"] != pole_official["piloto"]
        ):
            data["mais_rapido_classificacao"] = {
                "piloto": fastest_qual["piloto"],
                "equipe": fastest_qual["equipe"],
                "tempo_classificacao": fastest_qual["tempo_classificacao"],
                "grid_largada": fastest_qual["grid"],
            }
        if sprint_rows:
            data["sprint"] = [_compact_sprint_row(row) for row in sprint_rows]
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
            """
            MATCH (race:Corrida)-[:PERTENCE_A]->(t:Temporada {ano: $ano})
            RETURN count(race) AS total_corridas
            """,
            {"ano": ano},
        )
        traces.append(t0)
        total_corridas = int(count_rows[0]["total_corridas"]) if count_rows else 0
        if total_corridas == 0:
            return ToolResult(
                ok=False,
                error=f"Temporada {ano} não encontrada no grafo.",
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
                       c.motor_id AS motor_id,
                       c.pontos AS pontos,
                       c.campeao AS campeao
                ORDER BY CASE WHEN c.posicao IS NULL THEN 999 ELSE c.posicao END
                """,
                {"ano": ano},
            )
            traces.append(t2)
            data["equipes"] = e_rows

        return ToolResult(ok=True, data=data, cypher_traces=traces)

    # 4. grid_temporada
    def grid_temporada(self, ano: int, equipe: str | None = None) -> ToolResult:
        params: dict[str, Any] = {"ano": ano}
        team_name: str | None = None
        team_filter = ""

        if equipe:
            e_res = self._resolver.resolve(equipe, label="Equipe")
            if e_res.entity is None:
                return self._not_found(equipe, "Equipe", e_res.suggestions)
            params["team_id"] = e_res.entity.id
            team_name = e_res.entity.nome
            team_filter = "WHERE e.id = $team_id"

        rows, trace = self._run(
            "grid_temporada",
            f"""
            MATCH (t:Temporada {{ano: $ano}})<-[:NA_TEMPORADA]-(pa:Passagem)
            MATCH (p:Piloto)-[:TEVE_PASSAGEM]->(pa)
            MATCH (pa)-[:PELA_EQUIPE]->(e:Equipe)
            {team_filter}
            RETURN p.nome AS piloto, e.nome AS equipe,
                   pa.etapa_inicio AS etapa_inicio,
                   pa.etapa_fim AS etapa_fim,
                   pa.corridas AS corridas
            ORDER BY e.nome ASC, pa.etapa_inicio ASC, p.nome ASC
            """,
            params,
        )
        if not rows:
            alvo = f" pela equipe {team_name}" if team_name else ""
            return ToolResult(
                ok=False,
                error=f"Nenhuma passagem encontrada na temporada {ano}{alvo}.",
                cypher_traces=[trace],
            )

        pilotos_unicos = sorted({str(r["piloto"]) for r in rows})
        equipes_unicas = sorted({str(r["equipe"]) for r in rows})
        data = {
            "ano": ano,
            "filtro_equipe": team_name,
            "total_pilotos": len(pilotos_unicos),
            "total_equipes": len(equipes_unicas),
            "passagens": rows,
        }
        return ToolResult(ok=True, data=data, cypher_traces=[trace])

    # 5. desempenho_piloto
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
        team_id: str | None = None
        if equipe:
            e_res = self._resolver.resolve(equipe, label="Equipe")
            if e_res.entity is None:
                return self._not_found(equipe, "Equipe", e_res.suggestions)
            team_id = e_res.entity.id
            params["team_id"] = team_id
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
            RETURN count(DISTINCT CASE WHEN r.largou = true THEN race.id ELSE NULL END) AS corridas,
                   count(DISTINCT CASE WHEN r.posicao = 1 THEN race.id ELSE NULL END) AS vitorias,
                   count(
                       DISTINCT CASE WHEN r.posicao IS NOT NULL AND r.posicao <= 3
                                     THEN race.id ELSE NULL END
                   ) AS podios,
                   count(
                       DISTINCT CASE WHEN r.pole_position = true THEN race.id ELSE NULL END
                   ) AS poles,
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
                       r.grid AS grid, r.pontos AS pontos, r.status AS status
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
            tm_filters.append("t.ano = $ano")
        if team_id is not None:
            tm_params["team_id"] = team_id
            tm_filters.append("e.id = $team_id")
        tm_where = f"WHERE {' AND '.join(tm_filters)}" if tm_filters else ""

        tm_rows, t3 = self._run(
            "desempenho_piloto",
            f"""
            MATCH (p:Piloto {{id: $driver_id}})-[:TEVE_PASSAGEM]->(pa:Passagem)
            MATCH (pa)-[comp:COMPANHEIRO_DE]-(pa2:Passagem)
            MATCH (outro:Piloto)-[:TEVE_PASSAGEM]->(pa2)
            MATCH (pa)-[:PELA_EQUIPE]->(e:Equipe)
            MATCH (pa)-[:NA_TEMPORADA]->(t:Temporada)
            {tm_where}
            RETURN outro.nome AS companheiro, e.nome AS equipe, t.ano AS ano,
                   comp.etapa_inicio AS etapa_inicio, comp.etapa_fim AS etapa_fim,
                   comp.corridas AS corridas
            ORDER BY t.ano DESC, comp.etapa_inicio ASC
            """,
            tm_params,
        )
        traces.append(t3)

        summary = summary_rows[0] if summary_rows else {}
        data: dict[str, Any] = {
            "piloto": p_res.entity.nome,
            "filtros": {"equipe": team_name, "circuito": circuit_name, "ano": ano},
            "resumo": summary,
            "companheiros": tm_rows,
            "corridas_amostra": races_rows,
        }
        total_races = summary.get("corridas")
        if limite_corridas > 0 and isinstance(total_races, int) and total_races > len(races_rows):
            data["corridas_amostra_truncada"] = True
        return ToolResult(ok=True, data=data, cypher_traces=traces)

    # 6. comparar_pilotos (head-to-head)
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
        ano_filter = "WHERE ra.largou = true AND rb.largou = true"
        tm_filter = ""
        if ano is not None:
            params["ano"] = ano
            ano_filter += " AND race.ano = $ano"
            tm_filter = "WHERE t.ano = $ano"

        traces: list[CypherTrace] = []
        h2h_rows, t1 = self._run(
            "comparar_pilotos",
            f"""
            MATCH (pa:Piloto {{id: $id_a}})-[:OBTEVE]->(ra:Resultado)-[:NA_CORRIDA]->(race:Corrida)
            MATCH (pb:Piloto {{id: $id_b}})-[:OBTEVE]->(rb:Resultado)-[:NA_CORRIDA]->(race)
            {ano_filter}
            WITH race,
                 min(ra.posicao) AS a_pos,
                 min(rb.posicao) AS b_pos,
                 min(ra.posicao_classificacao) AS a_qual,
                 min(rb.posicao_classificacao) AS b_qual,
                 max(CASE WHEN ra.pole_position = true THEN 1 ELSE 0 END) AS a_pole,
                 max(CASE WHEN rb.pole_position = true THEN 1 ELSE 0 END) AS b_pole,
                 max(coalesce(ra.pontos, 0.0)) AS a_pts,
                 max(coalesce(rb.pontos, 0.0)) AS b_pts
            RETURN count(race) AS corridas_em_comum,
                   min(race.ano) AS primeiro_ano,
                   max(race.ano) AS ultimo_ano,
                   sum(
                       CASE WHEN a_pos IS NOT NULL AND b_pos IS NOT NULL AND a_pos < b_pos
                            THEN 1 ELSE 0 END
                   ) AS a_frente_corrida,
                   sum(
                       CASE WHEN a_pos IS NOT NULL AND b_pos IS NOT NULL AND b_pos < a_pos
                            THEN 1 ELSE 0 END
                   ) AS b_frente_corrida,
                   sum(
                       CASE WHEN a_qual IS NOT NULL AND b_qual IS NOT NULL AND a_qual < b_qual
                            THEN 1 ELSE 0 END
                   ) AS a_frente_classificacao,
                   sum(
                       CASE WHEN a_qual IS NOT NULL AND b_qual IS NOT NULL AND b_qual < a_qual
                            THEN 1 ELSE 0 END
                   ) AS b_frente_classificacao,
                   sum(CASE WHEN a_pos = 1 THEN 1 ELSE 0 END) AS a_vitorias,
                   sum(CASE WHEN b_pos = 1 THEN 1 ELSE 0 END) AS b_vitorias,
                   sum(CASE WHEN a_pos IS NOT NULL AND a_pos <= 3 THEN 1 ELSE 0 END) AS a_podios,
                   sum(CASE WHEN b_pos IS NOT NULL AND b_pos <= 3 THEN 1 ELSE 0 END) AS b_podios,
                   sum(a_pole) AS a_poles,
                   sum(b_pole) AS b_poles,
                   sum(a_pts) AS a_pontos,
                   sum(b_pts) AS b_pontos
            """,
            params,
        )
        traces.append(t1)

        tm_rows, t2 = self._run(
            "comparar_pilotos",
            f"""
            MATCH (pa:Piloto {{id: $id_a}})-[:TEVE_PASSAGEM]->(pa_s:Passagem)
            MATCH (pa_s)-[c:COMPANHEIRO_DE]-(pb_s:Passagem)
            MATCH (pb:Piloto {{id: $id_b}})-[:TEVE_PASSAGEM]->(pb_s)
            MATCH (pa_s)-[:PELA_EQUIPE]->(e:Equipe)
            MATCH (pa_s)-[:NA_TEMPORADA]->(t:Temporada)
            {tm_filter}
            RETURN t.ano AS ano, e.nome AS equipe,
                   c.etapa_inicio AS etapa_inicio, c.etapa_fim AS etapa_fim, c.corridas AS corridas
            ORDER BY t.ano, c.etapa_inicio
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
            "placar_confronto_direto_quem_ficou_a_frente": {
                "corrida_vezes_a_frente": {
                    res_a.entity.nome: row.get("a_frente_corrida", 0),
                    res_b.entity.nome: row.get("b_frente_corrida", 0),
                },
                "classificacao_vezes_a_frente": {
                    res_a.entity.nome: row.get("a_frente_classificacao", 0),
                    res_b.entity.nome: row.get("b_frente_classificacao", 0),
                },
            },
            "totais_individuais_nas_corridas_em_comum": {
                res_a.entity.nome: {
                    "vitorias_em_gp": row.get("a_vitorias", 0),
                    "podios": row.get("a_podios", 0),
                    "poles": row.get("a_poles", 0),
                    "pontos": row.get("a_pontos", 0.0),
                },
                res_b.entity.nome: {
                    "vitorias_em_gp": row.get("b_vitorias", 0),
                    "podios": row.get("b_podios", 0),
                    "poles": row.get("b_poles", 0),
                    "pontos": row.get("b_pontos", 0.0),
                },
            },
        }
        return ToolResult(ok=True, data=data, cypher_traces=traces)

    # 7. ranking
    def ranking(
        self,
        alvo: Literal["pilotos", "equipes", "motores"],
        metrica: Literal["vitorias", "podios", "poles", "titulos"],
        circuito: str | None = None,
        equipe: str | None = None,
        ano: int | None = None,
        limite: int = 10,
    ) -> ToolResult:
        traces: list[CypherTrace] = []

        if metrica == "titulos":
            if alvo == "motores":
                return ToolResult(
                    ok=False,
                    error="Ranking de títulos está disponível para 'pilotos' ou 'equipes'.",
                )
            label = "Piloto" if alvo == "pilotos" else "Equipe"
            params: dict[str, Any] = {"limite": limite}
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
                LIMIT $limite
                """,
                params,
            )
            traces.append(t1)
            return ToolResult(
                ok=True,
                data={"alvo": alvo, "metrica": metrica, "ranking": rows},
                cypher_traces=traces,
            )

        params = {"limite": limite}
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
            count_expr = "count(DISTINCT race.id)"
        elif alvo == "equipes":
            target_expr = "e.nome"
            match_extra = ""
            count_expr = "count(r)" if metrica == "podios" else "count(DISTINCT race.id)"
        else:
            target_expr = "m.nome"
            match_extra = "MATCH (r)-[:COM_MOTOR]->(m:Motor)"
            count_expr = "count(r)" if metrica == "podios" else "count(DISTINCT race.id)"

        rows, t1 = self._run(
            "ranking",
            f"""
            MATCH (r:Resultado)-[:NA_CORRIDA]->(race:Corrida)-[:DISPUTADA_EM]->(c:Circuito)
            MATCH (r)-[:PELA_EQUIPE]->(e:Equipe)
            {match_extra}
            {where_clause}
            RETURN {target_expr} AS nome, {count_expr} AS total
            ORDER BY total DESC, nome ASC
            LIMIT $limite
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
