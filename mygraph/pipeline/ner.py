"""Step 2: Dynamic entity extraction using GLiNER2."""
from __future__ import annotations

from mygraph.models import CharSpan, Entity

DEFAULT_LABELS = ["人物", "公司", "技术", "产品", "地点", "事件"]


class EntityExtractor:
    """Wraps GLiNER2 for dynamic-schema entity extraction."""

    def __init__(self, model_name: str = "urchade/gliner_multi-v2.1", device: str = "cpu"):
        from gliner import GLiNER  # type: ignore
        self._model = GLiNER.from_pretrained(model_name)
        self._device = device

    def extract(self, text: str, labels: list[str] | None = None) -> list[Entity]:
        """Extract entities from *text* using *labels* as the dynamic schema."""
        labels = labels or DEFAULT_LABELS
        raw = self._model.predict_entities(text, labels)
        return [
            Entity(
                name=e["text"],
                type=e["label"],
                span=CharSpan(start=e["start"], end=e["end"], text=e["text"]),
            )
            for e in raw
        ]
