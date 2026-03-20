"""Shared data models for the MyGraph pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Zone(Enum):
    GREEN = "green"
    GRAY = "gray"
    RED = "red"


@dataclass
class CharSpan:
    """Character-level span in the original text."""
    start: int
    end: int
    text: str


@dataclass
class MentionCluster:
    """Output of Step 1: coreference resolution."""
    # List of mention groups; each group shares the same referent.
    # clusters[i] = list of CharSpan for the i-th cluster.
    clusters: list[list[CharSpan]] = field(default_factory=list)

    def build_mapping(self) -> dict[tuple[int, int], str]:
        """Return {(start, end): canonical_name} for every mention.

        The canonical name is the longest mention in the cluster
        (heuristic: longest surface form is most likely the full name).
        """
        mapping: dict[tuple[int, int], str] = {}
        for cluster in self.clusters:
            canonical = max(cluster, key=lambda s: len(s.text)).text
            for span in cluster:
                mapping[(span.start, span.end)] = canonical
        return mapping


@dataclass
class Entity:
    """A named entity extracted by GLiNER2."""
    name: str
    type: str
    span: CharSpan


@dataclass
class Triple:
    """A relation triple with confidence score."""
    head: Entity
    relation: str
    tail: Entity
    confidence: float

    @property
    def zone(self) -> Zone:
        if self.confidence > 0.8:
            return Zone.GREEN
        if self.confidence < 0.3:
            return Zone.RED
        return Zone.GRAY


@dataclass
class AlignedEntity:
    """Entity after Step 4 node alignment."""
    entity: Entity
    # None means this is a brand-new node
    matched_node_id: Optional[str]
    similarity: float
    zone: Zone


@dataclass
class ResolvedTriple:
    """Triple after coreference replacement and node alignment."""
    head: AlignedEntity
    relation: str
    tail: AlignedEntity
    confidence: float
    zone: Zone  # worst zone among head / tail / relation confidence


@dataclass
class Episode:
    """One conversation turn (user message + LLM reply)."""
    user_message: str
    llm_reply: str

    @property
    def full_text(self) -> str:
        return f"{self.user_message}\n{self.llm_reply}"
