"""Step 3: Relation extraction (GLiREL) + coreference mapping replacement."""
from __future__ import annotations

from mygraph.models import Entity, Triple, Zone

DEFAULT_RELATIONS = ["创始人", "研发", "投资", "属于", "合作", "竞争"]


class RelationExtractor:
    """Wraps GLiREL for relation extraction with confidence scores."""

    def __init__(self, model_name: str = "jackboyla/gliner-biored-relation-type", device: str = "cpu"):
        from gliner import GLiNER  # type: ignore
        self._model = GLiNER.from_pretrained(model_name)

    def extract(
        self,
        text: str,
        entities: list[Entity],
        coref_mapping: dict[tuple[int, int], str],
        relation_labels: list[str] | None = None,
    ) -> list[Triple]:
        """Extract relations and apply coreference replacement.

        Args:
            text: Original text.
            entities: Entities from Step 2.
            coref_mapping: {(char_start, char_end): canonical_name} from Step 1.
            relation_labels: Dynamic relation schema.

        Returns:
            List of Triple (RED triples already filtered out).
        """
        relation_labels = relation_labels or DEFAULT_RELATIONS

        # Build GLiREL-compatible entity list
        gliner_entities = [
            {"text": e.name, "start": e.span.start, "end": e.span.end}
            for e in entities
        ]

        raw_relations = self._model.predict_relations(text, gliner_entities, relation_labels)

        triples: list[Triple] = []
        for rel in raw_relations:
            confidence: float = rel.get("score", 0.0)
            if confidence < 0.3:
                continue  # RED: discard

            head_entity = self._resolve_entity(rel["head"], entities, coref_mapping)
            tail_entity = self._resolve_entity(rel["tail"], entities, coref_mapping)

            triples.append(Triple(
                head=head_entity,
                relation=rel["label"],
                tail=tail_entity,
                confidence=confidence,
            ))

        return triples

    # ------------------------------------------------------------------

    def _resolve_entity(
        self,
        raw: dict,
        entities: list[Entity],
        coref_mapping: dict[tuple[int, int], str],
    ) -> Entity:
        """Replace pronoun entity with canonical name from coref mapping."""
        start, end = raw["start"], raw["end"]
        canonical = coref_mapping.get((start, end))
        name = canonical if canonical else raw["text"]

        # Find matching entity or create a placeholder
        for e in entities:
            if e.span.start == start and e.span.end == end:
                from mygraph.models import CharSpan
                return Entity(name=name, type=e.type, span=CharSpan(start=start, end=end, text=name))

        from mygraph.models import CharSpan
        return Entity(name=name, type="未知", span=CharSpan(start=start, end=end, text=name))
