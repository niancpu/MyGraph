"""Step 4: Node alignment and deduplication via Embedding API."""
from __future__ import annotations

import os
from typing import Protocol

from mygraph.models import AlignedEntity, Entity, Zone

# Thresholds (hardcoded per design decision)
MERGE_THRESHOLD = 0.85
NEW_NODE_THRESHOLD = 0.50


class EmbeddingClient(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbeddingClient:
    """Default embedding client using OpenAI-compatible API."""

    def __init__(self, model: str = "text-embedding-3-small", api_key: str | None = None):
        import openai  # type: ignore
        self._client = openai.OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])
        self._model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(input=texts, model=self._model)
        return [item.embedding for item in response.data]


class NodeAligner:
    """Aligns new entities against existing graph nodes using cosine similarity."""

    def __init__(self, embedding_client: EmbeddingClient):
        self._client = embedding_client

    def align(
        self,
        new_entities: list[Entity],
        existing_nodes: list[dict],  # [{"id": str, "name": str, "name_embedding": list[float]}]
    ) -> list[AlignedEntity]:
        """Align each new entity against existing nodes.

        Args:
            new_entities: Entities from Step 3 (after coref replacement).
            existing_nodes: Nodes already in the graph with their embeddings.

        Returns:
            List of AlignedEntity with zone classification.
        """
        if not new_entities:
            return []

        new_embeddings = self._client.embed([e.name for e in new_entities])

        results: list[AlignedEntity] = []
        for entity, emb in zip(new_entities, new_embeddings):
            best_id, best_sim = self._find_best_match(emb, existing_nodes)
            zone = self._classify(best_sim)
            results.append(AlignedEntity(
                entity=entity,
                matched_node_id=best_id if zone == Zone.GREEN else None,
                similarity=best_sim,
                zone=zone,
            ))

        return results

    # ------------------------------------------------------------------

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _find_best_match(
        self, embedding: list[float], nodes: list[dict]
    ) -> tuple[str | None, float]:
        if not nodes:
            return None, 0.0
        best_id, best_sim = None, -1.0
        for node in nodes:
            sim = self._cosine(embedding, node["name_embedding"])
            if sim > best_sim:
                best_sim = sim
                best_id = node["id"]
        return best_id, best_sim

    @staticmethod
    def _classify(similarity: float) -> Zone:
        if similarity > MERGE_THRESHOLD:
            return Zone.GREEN
        if similarity < NEW_NODE_THRESHOLD:
            return Zone.RED  # RED here means "brand new node" (not discarded)
        return Zone.GRAY
