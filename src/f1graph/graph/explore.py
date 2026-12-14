"""Read a bounded sample of paths behind one row of a graph tool."""

import re
from typing import Any

from pydantic import BaseModel, Field

from f1graph.graph.client import MemgraphClient
from f1graph.models import CypherTrace
from f1graph.tools.registry import ToolRegistry

MAX_MATCHES = 10


class Exploration(BaseModel):
    tool: str
    arguments: dict[str, Any]
    query_index: int = Field(ge=0)
    row: dict[str, Any]


def path_query(trace: CypherTrace, row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    # Only server-owned templates enter here. Match the selected grouping keys
    # before aggregation, retaining the original MATCH, OPTIONAL MATCH and WHERE.
    pattern, _, projection = trace.query.partition("RETURN ")
    params = trace.params.copy()
    paths: list[str] = []

    def name_path(_: re.Match[str]) -> str:
        paths.append(f"path{len(paths)}")
        return f"MATCH {paths[-1]} = ("

    pattern = re.sub(r"MATCH \(", name_path, pattern)
    conditions = []
    for prop, alias in re.findall(r"(\w+\.\w+) AS (\w+)", projection):
        if row[alias] is None:
            conditions.append(f"{prop} IS NULL")
        else:
            params[f"row_{alias}"] = row[alias]
            conditions.append(f"{prop} = $row_{alias}")
    if conditions:
        pattern += "WITH * WHERE " + " AND ".join(conditions) + "\n"
    return pattern + f"RETURN {', '.join(paths)} LIMIT {MAX_MATCHES + 1}", params


def explore(request: Exploration, registry: ToolRegistry, client: MemgraphClient) -> dict[str, Any]:
    if request.tool == "buscar_regras_f1" or request.tool not in registry.tool_names():
        raise ValueError("Selecione uma ferramenta do grafo.")
    result = registry.execute(request.tool, request.arguments)
    if request.query_index >= len(result.cypher_traces):
        raise ValueError("Consulta indisponível para estes argumentos.")
    trace = result.cypher_traces[request.query_index]
    row = next((item for item in trace.rows if item == request.row), None)
    if row is None:
        raise ValueError("A linha não consta no resultado atual. Repita a pergunta.")

    query, params = path_query(trace, row)
    records = client.query(query, params)
    nodes = {}
    edges = {}
    for record in records[:MAX_MATCHES]:
        for path in record.values():
            if path is None:
                continue
            for node in path.nodes:
                nodes[node.element_id] = {
                    "id": node.element_id,
                    "label": next(iter(node.labels)),
                    "properties": dict(node),
                }
            for edge in path.relationships:
                edges[edge.element_id] = {
                    "id": edge.element_id,
                    "source": edge.start_node.element_id,
                    "target": edge.end_node.element_id,
                    "label": edge.type,
                    "properties": dict(edge),
                }
    return {
        "nodes": list(nodes.values()),
        "edges": list(edges.values()),
        "truncated": len(records) > MAX_MATCHES,
        "query": query,
        "params": params,
    }
