"""Step 1: Coreference resolution using Maverick."""
from __future__ import annotations

from mygraph.models import CharSpan, MentionCluster


class CoreferenceResolver:
    """Wraps Maverick for coreference resolution."""

    def __init__(self, model_name: str = "sapienzanlp/maverick-mes-ontonotes", device: str = "cpu"):
        from maverick import Maverick  # type: ignore
        self._model = Maverick(hf_name_or_path=model_name, device=device)

    def resolve(self, text: str) -> MentionCluster:
        """Run coreference resolution on *text* and return a MentionCluster."""
        result = self._model.predict(text)
        clusters = self._convert(text, result)
        return MentionCluster(clusters=clusters)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _convert(self, text: str, result: dict) -> list[list[CharSpan]]:
        """Convert Maverick char offsets to CharSpan lists.

        Maverick returns:
          result['clusters_char_offsets']  — list[list[tuple[int, int]]]
        """
        raw_clusters: list[list[tuple[int, int]]] = result.get("clusters_char_offsets", [])

        clusters: list[list[CharSpan]] = []
        for char_spans_raw in raw_clusters:
            char_spans: list[CharSpan] = []
            for char_start, char_end in char_spans_raw:
                char_spans.append(CharSpan(start=char_start, end=char_end, text=text[char_start:char_end]))
            clusters.append(char_spans)

        return clusters
