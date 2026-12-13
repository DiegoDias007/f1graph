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


def chunks(items: list[dict[str, Any]], size: int = BATCH_SIZE):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def run_batched(client: MemgraphClient, cypher: str, rows: list[dict[str, Any]]) -> None:
    for batch in chunks(rows):
        client.execute(cypher, {"rows": batch})


def build_qualifying_lookup(raw_dir: Path) -> dict[tuple[int, str], dict[str, Any]]:
    """Map (raceId, driverId) to best qualifying time and official qualifying position."""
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
        lookup[(race_id, driver_id)] = {
            "posicao_classificacao": to_int(row.get("positionNumber")),
            "tempo_classificacao": best_time,
        }
    return lookup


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
    grands_prix = {
        row["id"]: row["fullName"] or row["name"]
        for row in read_csv(raw_dir / "f1db-grands-prix.csv")
    }
    constructors_by_id = {
        row["id"]: row["name"] for row in read_csv(raw_dir / "f1db-constructors.csv")
    }
    qualifying = build_qualifying_lookup(raw_dir)

    print("Clearing existing graph and creating indexes...")
    client.execute("MATCH (n) DETACH DELETE n")
    indexes = [
        "CREATE INDEX ON :Piloto(id);",
        "CREATE INDEX ON :Equipe(id);",
        "CREATE INDEX ON :Motor(id);",
        "CREATE INDEX ON :Circuito(id);",
        "CREATE INDEX ON :Temporada(ano);",
        "CREATE INDEX ON :Corrida(id);",
        "CREATE INDEX ON :Corrida(ano);",
        "CREATE INDEX ON :Resultado(id);",
        "CREATE INDEX ON :Resultado(posicao);",
        "CREATE INDEX ON :Resultado(pole_position);",
    ]
    for stmt in indexes:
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

    # 2. Constructors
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

    # 5. Seasons
    seasons_rows = [{"ano": int(row["year"])} for row in read_csv(raw_dir / "f1db-seasons.csv")]
    run_batched(
        client,
        """
        UNWIND $rows AS r
        CREATE (:Temporada {ano: r.ano})
        """,
        seasons_rows,
    )

    # 6. Races + DISPUTADA_EM + PERTENCE_A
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
                "nome": grands_prix.get(gp_id, row["officialName"]),
                "nome_oficial": row["officialName"] or grands_prix.get(gp_id, ""),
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
        """,
        races_rows,
    )

    # 7. Race results (reified Resultado node) + derive CORREU_POR and COMPANHEIRO_DE
    results_rows: list[dict[str, Any]] = []
    driver_team_rounds: dict[tuple[str, str, int], set[int]] = defaultdict(set)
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
        pole = to_bool(row.get("polePosition")) or (qual_pos == 1)
        reason = row.get("reasonRetired") or ""
        status = f"Abandonou ({reason})" if reason else "Completou"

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
                "pontos": to_float(row.get("points")) or 0.0,
                "status": status,
                "volta_mais_rapida": to_bool(row.get("fastestLap")),
            }
        )

        driver_team_rounds[(driver_id, constructor_id, year)].add(round_num)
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
            pontos: r.pontos,
            status: r.status,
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

    # 8. Season standings (CLASSIFICOU_EM)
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
            campeao: r.campeao
        }]->(t)
        """,
        team_standings_rows,
    )

    # 9. CORREU_POR (one edge per driver, team, season with round interval)
    correu_por_rows = [
        {
            "driver_id": driver_id,
            "constructor_id": constructor_id,
            "ano": year,
            "etapa_inicio": min(rounds),
            "etapa_fim": max(rounds),
            "corridas": len(rounds),
        }
        for (driver_id, constructor_id, year), rounds in driver_team_rounds.items()
    ]
    run_batched(
        client,
        """
        UNWIND $rows AS r
        MATCH (p:Piloto {id: r.driver_id})
        MATCH (e:Equipe {id: r.constructor_id})
        CREATE (p)-[:CORREU_POR {
            ano: r.ano,
            etapa_inicio: r.etapa_inicio,
            etapa_fim: r.etapa_fim,
            corridas: r.corridas
        }]->(e)
        """,
        correu_por_rows,
    )

    # 10. COMPANHEIRO_DE (per pair, team, season computed from shared races)
    teammate_rounds: dict[tuple[str, str, str, int], set[int]] = defaultdict(set)
    for (race_id, constructor_id), drivers in race_team_drivers.items():
        if len(drivers) < 2:
            continue
        year, round_num = race_meta[race_id]
        for d1, d2 in combinations(sorted(drivers), 2):
            teammate_rounds[(d1, d2, constructor_id, year)].add(round_num)

    teammate_rows = [
        {
            "d1": d1,
            "d2": d2,
            "equipe": constructors_by_id.get(constructor_id, constructor_id),
            "ano": year,
            "etapa_inicio": min(rounds),
            "etapa_fim": max(rounds),
            "corridas": len(rounds),
        }
        for (d1, d2, constructor_id, year), rounds in teammate_rounds.items()
    ]
    run_batched(
        client,
        """
        UNWIND $rows AS r
        MATCH (p1:Piloto {id: r.d1})
        MATCH (p2:Piloto {id: r.d2})
        CREATE (p1)-[:COMPANHEIRO_DE {
            ano: r.ano,
            equipe: r.equipe,
            etapa_inicio: r.etapa_inicio,
            etapa_fim: r.etapa_fim,
            corridas: r.corridas
        }]->(p2)
        """,
        teammate_rows,
    )

    counts = {
        "Piloto": len(drivers_rows),
        "Equipe": len(teams_rows),
        "Motor": len(engines_rows),
        "Circuito": len(circuits_rows),
        "Temporada": len(seasons_rows),
        "Corrida": len(races_rows),
        "Resultado": len(results_rows),
        "CORREU_POR": len(correu_por_rows),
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
