"""Step 5: LLM arbitration for gray-zone triples (barrel-effect batching)."""
from __future__ import annotations

import json
import os

from mygraph.models import ResolvedTriple, Zone


class LLMArbiter:
    """Sends gray-zone triples to an LLM for single-call arbitration."""

    SYSTEM_PROMPT = (
        "你是一个知识图谱仲裁助手。"
        "给定一组存疑的三元组和图谱上下文，判断每个三元组应该：\n"
        "1. 合并实体（merge）：指定应合并到哪个已有节点\n"
        "2. 确认关系（confirm）：直接写入图谱\n"
        "3. 丢弃（discard）：置信度不足，不写入\n"
        "以 JSON 数组返回，每项包含 index、action、reason 字段。"
    )

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: str | None = None):
        self._model = model
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")

    def arbitrate(
        self,
        gray_triples: list[ResolvedTriple],
        graph_context: str = "",
    ) -> list[dict]:
        """Send gray-zone triples to LLM and return arbitration decisions.

        Returns list of dicts: [{"index": int, "action": str, "reason": str}]
        """
        if not gray_triples:
            return []

        prompt = self._build_prompt(gray_triples, graph_context)
        response_text = self._call_llm(prompt)
        return self._parse_response(response_text)

    # ------------------------------------------------------------------

    def _build_prompt(self, triples: list[ResolvedTriple], context: str) -> str:
        lines = ["存疑三元组："]
        for i, t in enumerate(triples):
            lines.append(
                f"{i}. ({t.head.entity.name}, {t.relation}, {t.tail.entity.name})"
                f" — 置信度: {t.confidence:.2f}, 区域: {t.zone.value}"
            )
        if context:
            lines.append(f"\n图谱上下文：\n{context}")
        return "\n".join(lines)

    def _call_llm(self, prompt: str) -> str:
        # Try Anthropic first, fall back to OpenAI
        try:
            import anthropic  # type: ignore
            client = anthropic.Anthropic(api_key=self._api_key)
            msg = client.messages.create(
                model=self._model,
                max_tokens=1024,
                system=self.SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        except Exception:
            import openai  # type: ignore
            client = openai.OpenAI(api_key=self._api_key)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            return resp.choices[0].message.content or ""

    @staticmethod
    def _parse_response(text: str) -> list[dict]:
        # Extract JSON array from response
        start = text.find("[")
        end = text.rfind("]") + 1
        if start == -1 or end == 0:
            return []
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            return []
