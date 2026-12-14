"""Load F1DB CSV files into Memgraph following the F1Graph property graph schema."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from f1graph.config import get_settings
from f1graph.graph.client import MemgraphClient

BATCH_SIZE = 1500
NON_STARTED_STATUSES = frozenset({"DNS", "DNQ", "DNPQ", "DNP", "W"})


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def to_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def to_bool(value: str | None) -> bool:
    return (value or "").strip().lower() == "true"


def classify_status(position_text: str | None, reason: str | None) -> tuple[str, bool, str]:
    """Return (categoria_status, largou, status_legivel) from F1DB result columns."""
    raw_pos = (position_text or "").strip()
    clean_reason = (reason or "").strip()

    if raw_pos.isdigit():
        return "FINISHED", True, "Completou"

    category = raw_pos.upper() if raw_pos else "DNF"
    started = category not in NON_STARTED_STATUSES
    if clean_reason:
        return category, started, f"{category} ({clean_reason})"
    return category, started, category


def chunks(items: list[dict[str, Any]], size: int = BATCH_SIZE):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def run_batched(client: MemgraphClient, cypher: str, rows: list[dict[str, Any]]) -> None:
    for batch in chunks(rows):
        client.execute(cypher, {"rows": batch})


def build_qualifying_lookup(raw_dir: Path) -> dict[tuple[int, str], dict[str, Any]]:
    """Map (raceId, driverId) to best qualifying time (text + ms) and official position."""
    lookup: dict[tuple[int, str], dict[str, Any]] = {}
    path = raw_dir / "f1db-races-qualifying-results.csv"
    if not path.exists():
        return lookup

    for row in read_csv(path):
        race_id = to_int(row.get("raceId"))
        driver_id = row.get("driverId", "")
        if race_id is None or not driver_id:
            continue
        best_time = row.get("q3") or row.get("q2") or row.get("q1") or row.get("time") or None
        best_ms = to_int(
            row.get("q3Millis")
            or row.get("q2Millis")
            or row.get("q1Millis")
            or row.get("timeMillis")
        )
        lookup[(race_id, driver_id)] = {
            "posicao_classificacao": to_int(row.get("positionNumber")),
            "tempo_classificacao": best_time,
            "tempo_classificacao_ms": best_ms,
        }
    return lookup


def build_constructor_lineage(raw_dir: Path) -> list[dict[str, Any]]:
    """Extract deduplicated (successor)-[:SUCEDEU {ano_transicao}]->(predecessor) edges."""
    path = raw_dir / "f1db-constructors-chronology.csv"
    if not path.exists():
        return []

    chains: dict[str, list[tuple[int, str, str, str]]] = defaultdict(list)
    for row in read_csv(path):
        parent = row.get("parentConstructorId", "")
        constructor_id = row.get("constructorId", "")
        order = to_int(row.get("positionDisplayOrder"))
        if not parent or not constructor_id or order is None:
            continue
        chains[parent].append(
            (order, constructor_id, row.get("yearFrom", ""), row.get("yearTo", ""))
        )

    seen: set[tuple[str, str, int | None]] = set()
    lineage_rows: list[dict[str, Any]] = []
    for items in chains.values():
        items.sort(key=lambda x: x[0])
        for idx in range(len(items) - 1):
            _, prev_id, _, _ = items[idx]
            _, next_id, next_from, _ = items[idx + 1]
            if prev_id == next_id:
                continue
            transition_year = to_int(next_from)
            key = (next_id, prev_id, transition_year)
            if key in seen:
                continue
            seen.add(key)
            lineage_rows.append(
                {
                    "sucessora_id": next_id,
                    "antecessora_id": prev_id,
                    "ano_transicao": transition_year,
                }
            )
    return lineage_rows


def build_passagens_and_teammates(
    driver_year_appearances: dict[tuple[str, int], list[tuple[int, int, str]]],
    race_team_drivers: dict[tuple[int, str], set[str]],
    race_meta: dict[int, tuple[int, int]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Derive contiguous Passagem nodes per (driver, year, team) and COMPANHEIRO_DE edges."""
    passagem_rows: list[dict[str, Any]] = []
    race_driver_passagem: dict[tuple[int, str, str], str] = {}

    for (driver_id, year), appearances in driver_year_appearances.items():
        # Sort by round, deduplicating shared-car multiple rows in the same race/team.
        unique_apps = sorted(set(appearances), key=lambda x: (x[0], x[1], x[2]))
        stints: list[tuple[str, list[tuple[int, int]]]] = []
        for round_num, race_id, constructor_id in unique_apps:
            if stints and stints[-1][0] == constructor_id:
                stints[-1][1].append((round_num, race_id))
            else:
                stints.append((constructor_id, [(round_num, race_id)]))

        team_stint_counter: dict[str, int] = defaultdict(int)
        for constructor_id, stint_races in stints:
            team_stint_counter[constructor_id] += 1
            stint_idx = team_stint_counter[constructor_id]
            passagem_id = f"{year}:{driver_id}:{constructor_id}:{stint_idx}"
            rounds = sorted({r for r, _ in stint_races})
            passagem_rows.append(
                {
                    "id": passagem_id,
                    "driver_id": driver_id,
                    "constructor_id": constructor_id,
                    "ano": year,
                    "etapa_inicio": rounds[0],
                    "etapa_fim": rounds[-1],
                    "corridas": len(rounds),
                }
            )
            for _, race_id in stint_races:
                race_driver_passagem[(race_id, driver_id, constructor_id)] = passagem_id

    teammate_rounds: dict[tuple[str, str], set[int]] = defaultdict(set)
    for (race_id, constructor_id), drivers in race_team_drivers.items():
        if len(drivers) < 2:
            continue
        _, round_num = race_meta[race_id]
        for d1, d2 in combinations(sorted(drivers), 2):
            p1 = race_driver_passagem.get((race_id, d1, constructor_id))
            p2 = race_driver_passagem.get((race_id, d2, constructor_id))
            if p1 and p2 and p1 != p2:
                pair = (p1, p2) if p1 < p2 else (p2, p1)
                teammate_rounds[pair].add(round_num)

    teammate_rows = [
        {
            "p1_id": p1_id,
            "p2_id": p2_id,
            "etapa_inicio": min(rounds),
            "etapa_fim": max(rounds),
            "corridas": len(rounds),
        }
        for (p1_id, p2_id), rounds in teammate_rounds.items()
    ]
    return passagem_rows, teammate_rows


def load_graph(raw_dir: Path, client: MemgraphClient) -> dict[str, int]:
    required_files = [
        "f1db-countries.csv",
        "f1db-grands-prix.csv",
        "f1db-drivers.csv",
        "f1db-constructors.csv",
        "f1db-engine-manufacturers.csv",
        "f1db-circuits.csv",
        "f1db-seasons.csv",
        "f1db-races.csv",
        "f1db-races-race-results.csv",
        "f1db-seasons-driver-standings.csv",
        "f1db-seasons-constructor-standings.csv",
    ]
    missing = [name for name in required_files if not (raw_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing F1DB CSV files in {raw_dir}: {', '.join(missing)}. "
            "Run scripts/download_f1db.py first."
        )

    countries = {row["id"]: row["name"] for row in read_csv(raw_dir / "f1db-countries.csv")}
    grands_prix_rows = [
        {
            "id": row["id"],
            "nome": row["name"],
            "nome_completo": row["fullName"] or row["name"],
            "pais": countries.get(row.get("countryId", ""), row.get("countryId") or None),
        }
        for row in read_csv(raw_dir / "f1db-grands-prix.csv")
    ]
    grands_prix_names = {row["id"]: row["nome_completo"] for row in grands_prix_rows}
    qualifying = build_qualifying_lookup(raw_dir)

    print("Clearing existing graph and creating constraints and indexes...")
    client.execute("MATCH (n) DETACH DELETE n")
    schema_statements = [
        "CREATE CONSTRAINT ON (p:Piloto) ASSERT p.id IS UNIQUE;",
        "CREATE CONSTRAINT ON (e:Equipe) ASSERT e.id IS UNIQUE;",
        "CREATE CONSTRAINT ON (m:Motor) ASSERT m.id IS UNIQUE;",
        "CREATE CONSTRAINT ON (c:Circuito) ASSERT c.id IS UNIQUE;",
        "CREATE CONSTRAINT ON (gp:GrandePremio) ASSERT gp.id IS UNIQUE;",
        "CREATE CONSTRAINT ON (t:Temporada) ASSERT t.ano IS UNIQUE;",
        "CREATE CONSTRAINT ON (race:Corrida) ASSERT race.id IS UNIQUE;",
        "CREATE CONSTRAINT ON (res:Resultado) ASSERT res.id IS UNIQUE;",
        "CREATE CONSTRAINT ON (s:ResultadoSprint) ASSERT s.id IS UNIQUE;",
        "CREATE CONSTRAINT ON (pa:Passagem) ASSERT pa.id IS UNIQUE;",
        "CREATE INDEX ON :Piloto(id);",
        "CREATE INDEX ON :Equipe(id);",
        "CREATE INDEX ON :Motor(id);",
        "CREATE INDEX ON :Circuito(id);",
        "CREATE INDEX ON :GrandePremio(id);",
        "CREATE INDEX ON :Temporada(ano);",
        "CREATE INDEX ON :Corrida(id);",
        "CREATE INDEX ON :Corrida(ano);",
        "CREATE INDEX ON :Resultado(id);",
        "CREATE INDEX ON :Resultado(posicao);",
        "CREATE INDEX ON :Resultado(pole_position);",
        "CREATE INDEX ON :Resultado(largou);",
        "CREATE INDEX ON :ResultadoSprint(id);",
        "CREATE INDEX ON :ResultadoSprint(posicao);",
        "CREATE INDEX ON :Passagem(id);",
    ]
    for stmt in schema_statements:
        try:
            client.execute(stmt)
        except Exception:
            pass

    # 1. Drivers
    drivers_rows = [
        {
            "id": row["id"],
            "nome": row["name"],
            "nome_completo": row["fullName"] or row["name"],
            "codigo": row["abbreviation"] or None,
            "nacionalidade": countries.get(
                row["nationalityCountryId"], row["nationalityCountryId"]
            ),
            "data_nascimento": row["dateOfBirth"] or None,
        }
        for row in read_csv(raw_dir / "f1db-drivers.csv")
    ]
    run_batched(
        client,
        """
        UNWIND $rows AS r
        CREATE (:Piloto {
            id: r.id,
            nome: r.nome,
            nome_completo: r.nome_completo,
            codigo: r.codigo,
            nacionalidade: r.nacionalidade,
            data_nascimento: r.data_nascimento
        })
        """,
        drivers_rows,
    )

    # 2. Constructors + SUCEDEU lineage
    teams_rows = [
        {
            "id": row["id"],
            "nome": row["name"],
            "nome_completo": row["fullName"] or row["name"],
            "nacionalidade": countries.get(row["countryId"], row["countryId"]),
        }
        for row in read_csv(raw_dir / "f1db-constructors.csv")
    ]
    run_batched(
        client,
        """
        UNWIND $rows AS r
        CREATE (:Equipe {
            id: r.id,
            nome: r.nome,
            nome_completo: r.nome_completo,
            nacionalidade: r.nacionalidade
        })
        """,
        teams_rows,
    )

    lineage_rows = build_constructor_lineage(raw_dir)
    if lineage_rows:
        run_batched(
            client,
            """
            UNWIND $rows AS r
            MATCH (sucessora:Equipe {id: r.sucessora_id})
            MATCH (antecessora:Equipe {id: r.antecessora_id})
            CREATE (sucessora)-[:SUCEDEU {ano_transicao: r.ano_transicao}]->(antecessora)
            """,
            lineage_rows,
        )

    # 3. Engine manufacturers
    engines_rows = [
        {
            "id": row["id"],
            "nome": row["name"],
            "nacionalidade": countries.get(row["countryId"], row["countryId"]),
        }
        for row in read_csv(raw_dir / "f1db-engine-manufacturers.csv")
    ]
    run_batched(
        client,
        """
        UNWIND $rows AS r
        CREATE (:Motor {
            id: r.id,
            nome: r.nome,
            nacionalidade: r.nacionalidade
        })
        """,
        engines_rows,
    )

    # 4. Circuits
    circuits_rows = [
        {
            "id": row["id"],
            "nome": row["name"],
            "nome_completo": row["fullName"] or row["name"],
            "cidade": row["placeName"] or None,
            "pais": countries.get(row["countryId"], row["countryId"]),
            "tipo": row["type"] or None,
            "comprimento_km": to_float(row.get("length")),
        }
        for row in read_csv(raw_dir / "f1db-circuits.csv")
    ]
    run_batched(
        client,
        """
        UNWIND $rows AS r
        CREATE (:Circuito {
            id: r.id,
            nome: r.nome,
            nome_completo: r.nome_completo,
            cidade: r.cidade,
            pais: r.pais,
            tipo: r.tipo,
            comprimento_km: r.comprimento_km
        })
        """,
        circuits_rows,
    )

    # 5. Grands Prix
    run_batched(
        client,
        """
        UNWIND $rows AS r
        CREATE (:GrandePremio {
            id: r.id,
            nome: r.nome,
            nome_completo: r.nome_completo,
            pais: r.pais
        })
        """,
        grands_prix_rows,
    )

    # 6. Seasons
    seasons_rows = [{"ano": int(row["year"])} for row in read_csv(raw_dir / "f1db-seasons.csv")]
    run_batched(
        client,
        """
        UNWIND $rows AS r
        CREATE (:Temporada {ano: r.ano})
        """,
        seasons_rows,
    )

    # 7. Races + DISPUTADA_EM + PERTENCE_A + EDICAO_DE
    races_rows = []
    race_meta: dict[int, tuple[int, int]] = {}
    for row in read_csv(raw_dir / "f1db-races.csv"):
        race_id = int(row["id"])
        year = int(row["year"])
        round_num = int(row["round"])
        race_meta[race_id] = (year, round_num)
        gp_id = row["grandPrixId"]
        races_rows.append(
            {
                "id": race_id,
                "nome": grands_prix_names.get(gp_id, row["officialName"]),
                "nome_oficial": row["officialName"] or grands_prix_names.get(gp_id, ""),
                "gp_id": gp_id,
                "ano": year,
                "etapa": round_num,
                "data": row["date"] or None,
                "voltas": to_int(row.get("laps")),
                "circuit_id": row["circuitId"],
            }
        )
    run_batched(
        client,
        """
        UNWIND $rows AS r
        MATCH (c:Circuito {id: r.circuit_id})
        MATCH (t:Temporada {ano: r.ano})
        MATCH (gp:GrandePremio {id: r.gp_id})
        CREATE (race:Corrida {
            id: r.id,
            nome: r.nome,
            nome_oficial: r.nome_oficial,
            gp_id: r.gp_id,
            ano: r.ano,
            etapa: r.etapa,
            data: r.data,
            voltas: r.voltas
        })
        CREATE (race)-[:DISPUTADA_EM]->(c)
        CREATE (race)-[:PERTENCE_A]->(t)
        CREATE (race)-[:EDICAO_DE]->(gp)
        """,
        races_rows,
    )

    # 8. Race results (reified Resultado node) + collect started appearances for Passagem
    results_rows: list[dict[str, Any]] = []
    driver_year_appearances: dict[tuple[str, int], list[tuple[int, int, str]]] = defaultdict(list)
    race_team_drivers: dict[tuple[int, str], set[str]] = defaultdict(set)

    for row in read_csv(raw_dir / "f1db-races-race-results.csv"):
        race_id = int(row["raceId"])
        year = int(row["year"])
        round_num = int(row["round"])
        driver_id = row["driverId"]
        constructor_id = row["constructorId"]
        engine_id = row["engineManufacturerId"] or None
        order = row["positionDisplayOrder"]

        qual = qualifying.get((race_id, driver_id), {})
        qual_pos = to_int(row.get("qualificationPositionNumber")) or qual.get(
            "posicao_classificacao"
        )
        grid_pos = to_int(row.get("gridPositionNumber"))
        pole = to_bool(row.get("polePosition"))
        reason = (row.get("reasonRetired") or "").strip() or None
        categoria_status, largou, status = classify_status(row.get("positionText"), reason)

        results_rows.append(
            {
                "id": f"{race_id}:{driver_id}:{order}",
                "race_id": race_id,
                "driver_id": driver_id,
                "constructor_id": constructor_id,
                "engine_id": engine_id,
                "posicao": to_int(row.get("positionNumber")),
                "posicao_texto": row.get("positionText") or None,
                "grid": grid_pos,
                "posicao_classificacao": qual_pos,
                "pole_position": pole,
                "tempo_classificacao": qual.get("tempo_classificacao"),
                "tempo_classificacao_ms": qual.get("tempo_classificacao_ms"),
                "pontos": to_float(row.get("points")) or 0.0,
                "status": status,
                "categoria_status": categoria_status,
                "largou": largou,
                "motivo_abandono": reason,
                "carro_compartilhado": to_bool(row.get("sharedCar")),
                "volta_mais_rapida": to_bool(row.get("fastestLap")),
            }
        )

        if largou:
            driver_year_appearances[(driver_id, year)].append((round_num, race_id, constructor_id))
            race_team_drivers[(race_id, constructor_id)].add(driver_id)

    print(f"Loading {len(results_rows)} race results...")
    run_batched(
        client,
        """
        UNWIND $rows AS r
        MATCH (p:Piloto {id: r.driver_id})
        MATCH (c:Corrida {id: r.race_id})
        MATCH (e:Equipe {id: r.constructor_id})
        CREATE (res:Resultado {
            id: r.id,
            posicao: r.posicao,
            posicao_texto: r.posicao_texto,
            grid: r.grid,
            posicao_classificacao: r.posicao_classificacao,
            pole_position: r.pole_position,
            tempo_classificacao: r.tempo_classificacao,
            tempo_classificacao_ms: r.tempo_classificacao_ms,
            pontos: r.pontos,
            status: r.status,
            categoria_status: r.categoria_status,
            largou: r.largou,
            motivo_abandono: r.motivo_abandono,
            carro_compartilhado: r.carro_compartilhado,
            volta_mais_rapida: r.volta_mais_rapida
        })
        CREATE (p)-[:OBTEVE]->(res)
        CREATE (res)-[:NA_CORRIDA]->(c)
        CREATE (res)-[:PELA_EQUIPE]->(e)
        """,
        results_rows,
    )

    engine_links = [
        {"res_id": r["id"], "engine_id": r["engine_id"]}
        for r in results_rows
        if r["engine_id"]
    ]
    run_batched(
        client,
        """
        UNWIND $rows AS r
        MATCH (res:Resultado {id: r.res_id})
        MATCH (m:Motor {id: r.engine_id})
        CREATE (res)-[:COM_MOTOR]->(m)
        """,
        engine_links,
    )

    # 9. Sprint results (ResultadoSprint)
    sprint_rows: list[dict[str, Any]] = []
    sprint_path = raw_dir / "f1db-races-sprint-race-results.csv"
    if sprint_path.exists():
        for row in read_csv(sprint_path):
            race_id = int(row["raceId"])
            driver_id = row["driverId"]
            constructor_id = row["constructorId"]
            engine_id = row["engineManufacturerId"] or None
            order = row["positionDisplayOrder"]
            reason = (row.get("reasonRetired") or "").strip() or None
            categoria_status, largou, status = classify_status(row.get("positionText"), reason)
            sprint_rows.append(
                {
                    "id": f"sprint:{race_id}:{driver_id}:{order}",
                    "race_id": race_id,
                    "driver_id": driver_id,
                    "constructor_id": constructor_id,
                    "engine_id": engine_id,
                    "posicao": to_int(row.get("positionNumber")),
                    "posicao_texto": row.get("positionText") or None,
                    "grid": to_int(row.get("gridPositionNumber")),
                    "pontos": to_float(row.get("points")) or 0.0,
                    "status": status,
                    "categoria_status": categoria_status,
                    "largou": largou,
                    "motivo_abandono": reason,
                    "volta_mais_rapida": to_bool(row.get("fastestLap")),
                }
            )

        print(f"Loading {len(sprint_rows)} sprint results...")
        run_batched(
            client,
            """
            UNWIND $rows AS r
            MATCH (p:Piloto {id: r.driver_id})
            MATCH (c:Corrida {id: r.race_id})
            MATCH (e:Equipe {id: r.constructor_id})
            CREATE (s:ResultadoSprint {
                id: r.id,
                posicao: r.posicao,
                posicao_texto: r.posicao_texto,
                grid: r.grid,
                pontos: r.pontos,
                status: r.status,
                categoria_status: r.categoria_status,
                largou: r.largou,
                motivo_abandono: r.motivo_abandono,
                volta_mais_rapida: r.volta_mais_rapida
            })
            CREATE (p)-[:OBTEVE_SPRINT]->(s)
            CREATE (s)-[:NA_CORRIDA]->(c)
            CREATE (s)-[:PELA_EQUIPE]->(e)
            """,
            sprint_rows,
        )

        sprint_engine_links = [
            {"res_id": r["id"], "engine_id": r["engine_id"]}
            for r in sprint_rows
            if r["engine_id"]
        ]
        run_batched(
            client,
            """
            UNWIND $rows AS r
            MATCH (s:ResultadoSprint {id: r.res_id})
            MATCH (m:Motor {id: r.engine_id})
            CREATE (s)-[:COM_MOTOR]->(m)
            """,
            sprint_engine_links,
        )

    # 10. Season standings (CLASSIFICOU_EM)
    driver_standings_rows = [
        {
            "driver_id": row["driverId"],
            "ano": int(row["year"]),
            "posicao": to_int(row.get("positionNumber")),
            "pontos": to_float(row.get("points")) or 0.0,
            "campeao": to_bool(row.get("championshipWon")),
        }
        for row in read_csv(raw_dir / "f1db-seasons-driver-standings.csv")
        if row.get("driverId")
    ]
    run_batched(
        client,
        """
        UNWIND $rows AS r
        MATCH (p:Piloto {id: r.driver_id})
        MATCH (t:Temporada {ano: r.ano})
        CREATE (p)-[:CLASSIFICOU_EM {
            posicao: r.posicao,
            pontos: r.pontos,
            campeao: r.campeao
        }]->(t)
        """,
        driver_standings_rows,
    )

    team_standings_rows = [
        {
            "constructor_id": row["constructorId"],
            "ano": int(row["year"]),
            "posicao": to_int(row.get("positionNumber")),
            "pontos": to_float(row.get("points")) or 0.0,
            "campeao": to_bool(row.get("championshipWon")),
            "motor_id": row.get("engineManufacturerId") or None,
        }
        for row in read_csv(raw_dir / "f1db-seasons-constructor-standings.csv")
        if row.get("constructorId")
    ]
    run_batched(
        client,
        """
        UNWIND $rows AS r
        MATCH (e:Equipe {id: r.constructor_id})
        MATCH (t:Temporada {ano: r.ano})
        CREATE (e)-[:CLASSIFICOU_EM {
            posicao: r.posicao,
            pontos: r.pontos,
            campeao: r.campeao,
            motor_id: r.motor_id
        }]->(t)
        """,
        team_standings_rows,
    )

    # 11. Reified Passagem nodes (Piloto -> Passagem -> Equipe & Temporada) + COMPANHEIRO_DE
    passagem_rows, teammate_rows = build_passagens_and_teammates(
        driver_year_appearances, race_team_drivers, race_meta
    )
    run_batched(
        client,
        """
        UNWIND $rows AS r
        MATCH (p:Piloto {id: r.driver_id})
        MATCH (e:Equipe {id: r.constructor_id})
        MATCH (t:Temporada {ano: r.ano})
        CREATE (pa:Passagem {
            id: r.id,
            etapa_inicio: r.etapa_inicio,
            etapa_fim: r.etapa_fim,
            corridas: r.corridas
        })
        CREATE (p)-[:TEVE_PASSAGEM]->(pa)
        CREATE (pa)-[:PELA_EQUIPE]->(e)
        CREATE (pa)-[:NA_TEMPORADA]->(t)
        """,
        passagem_rows,
    )

    run_batched(
        client,
        """
        UNWIND $rows AS r
        MATCH (pa1:Passagem {id: r.p1_id})
        MATCH (pa2:Passagem {id: r.p2_id})
        CREATE (pa1)-[:COMPANHEIRO_DE {
            etapa_inicio: r.etapa_inicio,
            etapa_fim: r.etapa_fim,
            corridas: r.corridas
        }]->(pa2)
        """,
        teammate_rows,
    )

    counts = {
        "Piloto": len(drivers_rows),
        "Equipe": len(teams_rows),
        "Motor": len(engines_rows),
        "Circuito": len(circuits_rows),
        "GrandePremio": len(grands_prix_rows),
        "Temporada": len(seasons_rows),
        "Corrida": len(races_rows),
        "Resultado": len(results_rows),
        "ResultadoSprint": len(sprint_rows),
        "Passagem": len(passagem_rows),
        "SUCEDEU": len(lineage_rows),
        "COMPANHEIRO_DE": len(teammate_rows),
    }
    print("Graph load complete:", counts)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Load F1DB CSVs into Memgraph.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Directory with F1DB CSV files.")
    args = parser.parse_args()

    settings = get_settings()
    raw_dir = args.raw_dir or settings.raw_data_dir

    with MemgraphClient(
        uri=settings.memgraph_uri,
        user=settings.memgraph_user,
        password=settings.memgraph_password,
    ) as client:
        if not client.ping():
            raise RuntimeError(
                f"Cannot reach Memgraph at {settings.memgraph_uri}. "
                "Start it with: docker compose up -d"
            )
        load_graph(raw_dir, client)


if __name__ == "__main__":
    main()
