"""Storage layer: KùzuDB writer compatible with Graphiti schema."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from mygraph.models import AlignedEntity, ResolvedTriple, Zone


class GraphWriter:
    """Writes resolved triples to KùzuDB using Graphiti-compatible schema.

    Schema reference (Graphiti):
      EntityNode: uuid, name, name_embedding, summary, group_id, created_at
      EntityEdge: uuid, source_node_uuid, target_node_uuid, name, fact,
                  fact_embedding, episodes, created_at, expired_at,
                  valid_at, invalid_at
    """

    def __init__(self, db_path: str, group_id: str = "default"):
        import kuzu  # type: ignore
        self._db = kuzu.Database(db_path)
        self._conn = kuzu.Connection(self._db)
        self._group_id = group_id
        self._ensure_schema()

    def write_triples(self, triples: list[ResolvedTriple], episode_id: str | None = None) -> None:
        """Persist finalized triples to the graph."""
        episode_id = episode_id or str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        for triple in triples:
            head_id = self._upsert_node(triple.head, now)
            tail_id = self._upsert_node(triple.tail, now)
            self._insert_edge(head_id, tail_id, triple, episode_id, now)

    # ------------------------------------------------------------------

    def _upsert_node(self, aligned: AlignedEntity, now: str) -> str:
        if aligned.zone == Zone.GREEN and aligned.matched_node_id:
            return aligned.matched_node_id

        node_id = str(uuid.uuid4())
        self._conn.execute(
            "CREATE (n:EntityNode {uuid: $uuid, name: $name, group_id: $gid, created_at: $ts})",
            {"uuid": node_id, "name": aligned.entity.name, "gid": self._group_id, "ts": now},
        )
        return node_id

    def _insert_edge(
        self,
        head_id: str,
        tail_id: str,
        triple: ResolvedTriple,
        episode_id: str,
        now: str,
    ) -> None:
        edge_id = str(uuid.uuid4())
        self._conn.execute(
            """
            MATCH (h:EntityNode {uuid: $hid}), (t:EntityNode {uuid: $tid})
            CREATE (h)-[:EntityEdge {
                uuid: $eid,
                name: $name,
                fact: $fact,
                episodes: $eps,
                created_at: $ts,
                valid_at: $ts
            }]->(t)
            """,
            {
                "hid": head_id,
                "tid": tail_id,
                "eid": edge_id,
                "name": triple.relation,
                "fact": f"{triple.head.entity.name} {triple.relation} {triple.tail.entity.name}",
                "eps": [episode_id],
                "ts": now,
            },
        )

    def _ensure_schema(self) -> None:
        """Create tables if they don't exist (idempotent)."""
        stmts = [
            """
            CREATE NODE TABLE IF NOT EXISTS EntityNode (
                uuid STRING,
                name STRING,
                name_embedding FLOAT[],
                summary STRING,
                group_id STRING,
                created_at STRING,
                PRIMARY KEY (uuid)
            )
            """,
            """
            CREATE REL TABLE IF NOT EXISTS EntityEdge (
                FROM EntityNode TO EntityNode,
                uuid STRING,
                name STRING,
                fact STRING,
                fact_embedding FLOAT[],
                episodes STRING[],
                created_at STRING,
                expired_at STRING,
                valid_at STRING,
                invalid_at STRING
            )
            """,
        ]
        for stmt in stmts:
            try:
                self._conn.execute(stmt)
            except Exception:
                pass  # Table already exists
