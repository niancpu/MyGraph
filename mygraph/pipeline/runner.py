"""Pipeline runner: orchestrates all 5 steps for one episode."""
from __future__ import annotations

import asyncio
from typing import Callable

from mygraph.models import Episode, ResolvedTriple, Zone
from mygraph.pipeline.coref import CoreferenceResolver
from mygraph.pipeline.ner import EntityExtractor
from mygraph.pipeline.rel import RelationExtractor
from mygraph.pipeline.align import NodeAligner
from mygraph.pipeline.llm_arbiter import LLMArbiter


class PipelineRunner:
    """Runs the 5-step ingestion pipeline for a single episode.

    Usage::

        runner = PipelineRunner(...)
        await runner.run_async(episode, existing_nodes, graph_context)
    """

    def __init__(
        self,
        coref: CoreferenceResolver,
        ner: EntityExtractor,
        rel: RelationExtractor,
        aligner: NodeAligner,
        arbiter: LLMArbiter,
        entity_labels: list[str] | None = None,
        relation_labels: list[str] | None = None,
        on_write: Callable[[list[ResolvedTriple]], None] | None = None,
    ):
        self._coref = coref
        self._ner = ner
        self._rel = rel
        self._aligner = aligner
        self._arbiter = arbiter
        self._entity_labels = entity_labels
        self._relation_labels = relation_labels
        self._on_write = on_write  # callback to persist triples to KùzuDB

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        episode: Episode,
        existing_nodes: list[dict],
        graph_context: str = "",
    ) -> list[ResolvedTriple]:
        """Synchronous wrapper around run_async."""
        return asyncio.get_event_loop().run_until_complete(
            self.run_async(episode, existing_nodes, graph_context)
        )

    async def run_async(
        self,
        episode: Episode,
        existing_nodes: list[dict],
        graph_context: str = "",
    ) -> list[ResolvedTriple]:
        """Run the full pipeline and return finalized triples."""
        text = episode.full_text

        # Step 1: Coreference resolution
        mention_cluster = self._coref.resolve(text)
        coref_mapping = mention_cluster.build_mapping()

        # Step 2: Entity extraction
        entities = self._ner.extract(text, labels=self._entity_labels)

        # Step 3: Relation extraction + coref replacement
        raw_triples = self._rel.extract(
            text, entities, coref_mapping, relation_labels=self._relation_labels
        )

        # Step 4: Node alignment (collect unique entities from triples)
        unique_entities = {e.span.start: e for t in raw_triples for e in (t.head, t.tail)}
        aligned = self._aligner.align(list(unique_entities.values()), existing_nodes)
        aligned_map = {a.entity.span.start: a for a in aligned}

        # Build ResolvedTriple list
        resolved: list[ResolvedTriple] = []
        for triple in raw_triples:
            head_aligned = aligned_map.get(triple.head.span.start)
            tail_aligned = aligned_map.get(triple.tail.span.start)
            if head_aligned is None or tail_aligned is None:
                continue

            # Barrel effect: worst zone wins
            rel_zone = triple.zone
            worst = self._worst_zone(head_aligned.zone, tail_aligned.zone, rel_zone)

            resolved.append(ResolvedTriple(
                head=head_aligned,
                relation=triple.relation,
                tail=tail_aligned,
                confidence=triple.confidence,
                zone=worst,
            ))

        # Step 5: LLM arbitration for gray-zone triples
        green = [t for t in resolved if t.zone == Zone.GREEN]
        gray = [t for t in resolved if t.zone == Zone.GRAY]

        finalized = list(green)
        if gray:
            decisions = self._arbiter.arbitrate(gray, graph_context)
            for decision in decisions:
                idx = decision.get("index", -1)
                action = decision.get("action", "discard")
                if 0 <= idx < len(gray) and action in ("confirm", "merge"):
                    finalized.append(gray[idx])

        if self._on_write and finalized:
            self._on_write(finalized)

        return finalized

    # ------------------------------------------------------------------

    @staticmethod
    def _worst_zone(*zones: Zone) -> Zone:
        if Zone.GRAY in zones:
            return Zone.GRAY
        if Zone.RED in zones:
            return Zone.RED
        return Zone.GREEN
