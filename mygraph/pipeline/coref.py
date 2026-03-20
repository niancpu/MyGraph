"""Step 1: Coreference resolution using Maverick."""
from __future__ import annotations

from mygraph.models import CharSpan, MentionCluster


class CoreferenceResolver:
    """Wraps Maverick for coreference resolution.

    Maverick uses its own tokenizer; token offsets must be converted to
    character offsets so they share a coordinate system with GLiNER2 spans.
    """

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
        """Convert Maverick token offsets → character offsets.

        Maverick returns:
          result['tokens']                  — list[str], tokenized text
          result['clusters_text_mentions']  — list[list[str]], surface forms
          result['clusters_token_offsets']  — list[list[tuple[int,int]]]
        """
        tokens: list[str] = result.get("tokens", [])
        token_char_starts = self._build_token_char_map(text, tokens)

        raw_clusters: list[list[tuple[int, int]]] = result.get("clusters_token_offsets", [])
        text_mentions: list[list[str]] = result.get("clusters_text_mentions", [])

        clusters: list[list[CharSpan]] = []
        for cluster_idx, token_spans in enumerate(raw_clusters):
            char_spans: list[CharSpan] = []
            for span_idx, (tok_start, tok_end) in enumerate(token_spans):
                char_start = token_char_starts[tok_start]
                # end is inclusive in Maverick; compute char end from last token
                last_tok = tokens[tok_end] if tok_end < len(tokens) else ""
                char_end = token_char_starts[tok_end] + len(last_tok)
                surface = text[char_start:char_end]
                char_spans.append(CharSpan(start=char_start, end=char_end, text=surface))
            clusters.append(char_spans)

        return clusters

    @staticmethod
    def _build_token_char_map(text: str, tokens: list[str]) -> list[int]:
        """Return char_start[i] = character index where tokens[i] begins in *text*."""
        char_starts: list[int] = []
        cursor = 0
        for tok in tokens:
            # Skip whitespace between tokens
            while cursor < len(text) and text[cursor] == " ":
                cursor += 1
            char_starts.append(cursor)
            cursor += len(tok)
        return char_starts
