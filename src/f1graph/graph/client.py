from __future__ import annotations

from typing import Any

from neo4j import Driver, GraphDatabase


class MemgraphClient:
    """Thin wrapper over the Bolt driver for Memgraph."""

    def __init__(self, uri: str, user: str = "", password: str = "") -> None:
        auth = (user, password) if user or password else None
        self._driver: Driver = GraphDatabase.driver(uri, auth=auth)

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> MemgraphClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def ping(self) -> bool:
        try:
            rows = self.query("RETURN 1 AS ok")
            return bool(rows and rows[0].get("ok") == 1)
        except Exception:
            return False

    def query(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        with self._driver.session() as session:
            result = session.run(cypher, params or {})
            return [dict(record) for record in result]

    def execute(self, cypher: str, params: dict[str, Any] | None = None) -> None:
        with self._driver.session() as session:
            session.run(cypher, params or {}).consume()
