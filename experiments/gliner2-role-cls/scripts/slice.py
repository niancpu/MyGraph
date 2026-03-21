"""
Task 2: Tokenizer 切片。

输入：data/cleaned_texts.jsonl
输出：data/chunks.jsonl
统计：data/chunk_stats.txt
"""

import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
INPUT_FILE = DATA_DIR / "cleaned_texts.jsonl"
OUTPUT_FILE = DATA_DIR / "chunks.jsonl"
STATS_FILE = DATA_DIR / "chunk_stats.txt"

MIN_CHARS = 100
MAX_CHARS = 800


def split_by_sentence(text: str) -> list[str]:
    """按句号/问号/感叹号切句，保留标点。"""
    parts = re.split(r"(?<=[。！？!?])", text)
    return [p for p in parts if p.strip()]


def slice_article(article_id: str, text: str) -> list[dict]:
    paragraphs = re.split(r"\n\n+", text)
    segments = []
    buf = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # 单段超长，先按句切
        if len(para) > MAX_CHARS:
            # 先把 buf 里的内容 flush
            if buf:
                segments.append(buf.strip())
                buf = ""
            sentences = split_by_sentence(para)
            tmp = ""
            for s in sentences:
                if len(tmp) + len(s) > MAX_CHARS and tmp:
                    segments.append(tmp.strip())
                    tmp = s
                else:
                    tmp += s
            if tmp:
                segments.append(tmp.strip())
        else:
            # 短段合并
            if len(buf) + len(para) < MIN_CHARS:
                buf = (buf + "\n\n" + para).strip() if buf else para
            elif len(buf) + len(para) <= MAX_CHARS:
                buf = (buf + "\n\n" + para).strip() if buf else para
            else:
                if buf:
                    segments.append(buf.strip())
                buf = para

    if buf:
        segments.append(buf.strip())

    chunks = []
    char_offset = 0
    for i, seg in enumerate(segments):
        chunk_id = f"{article_id}_c{i:03d}"
        # find actual offset in original text
        pos = text.find(seg[:30], char_offset)
        if pos == -1:
            pos = char_offset
        chunks.append({
            "chunk_id": chunk_id,
            "article_id": article_id,
            "text": seg,
            "char_offset": pos,
        })
        char_offset = pos + len(seg)

    return chunks


def main():
    articles = [json.loads(l) for l in open(INPUT_FILE, encoding="utf-8")]

    all_chunks = []
    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for a in articles:
            chunks = slice_article(a["id"], a["text"])
            for c in chunks:
                out.write(json.dumps(c, ensure_ascii=False) + "\n")
            all_chunks.extend(chunks)

    lengths = [len(c["text"]) for c in all_chunks]
    avg = sum(lengths) // len(lengths)
    buckets = {"<200": 0, "200-400": 0, "400-600": 0, "600-800": 0, ">800": 0}
    for l in lengths:
        if l < 200:
            buckets["<200"] += 1
        elif l < 400:
            buckets["200-400"] += 1
        elif l < 600:
            buckets["400-600"] += 1
        elif l <= 800:
            buckets["600-800"] += 1
        else:
            buckets[">800"] += 1

    with open(STATS_FILE, "w", encoding="utf-8") as f:
        f.write(f"Total chunks: {len(all_chunks)}\n")
        f.write(f"Avg length: {avg} chars\n")
        f.write(f"Min: {min(lengths)} | Max: {max(lengths)}\n\n")
        f.write("Length distribution:\n")
        for k, v in buckets.items():
            bar = "#" * (v * 40 // len(lengths))
            f.write(f"  {k:>8}: {v:4d} {bar}\n")

    print(f"Total chunks: {len(all_chunks)} | Avg: {avg} chars")
    print(f"Distribution: {buckets}")
    print(f"Output -> {OUTPUT_FILE}")
    print(f"Stats  -> {STATS_FILE}")


if __name__ == "__main__":
    main()
