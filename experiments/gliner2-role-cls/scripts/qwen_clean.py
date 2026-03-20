"""
Task 1: Qwen 清洗原始文本（分块版）。

输入：data/rule_cleaned_texts.jsonl（规则预清洗结果）
输出：data/cleaned_texts.jsonl
预览：data/preview_qwen_cleaned.txt

策略：按段落（\\n\\n）切块，每块 ≤ CHUNK_TOKENS token，
      逐块发给 Qwen 清洗，结果拼回完整文章。
"""

import json
import re
import time
from pathlib import Path

import requests
import tiktoken

DATA_DIR = Path(__file__).parent.parent / "data"
INPUT_FILE = DATA_DIR / "rule_cleaned_texts.jsonl"
OUTPUT_FILE = DATA_DIR / "cleaned_texts.jsonl"
PREVIEW_FILE = DATA_DIR / "preview_qwen_cleaned.txt"

MODEL_NAME = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434/api/chat"
REQUEST_INTERVAL = 0.3
TIMEOUT = 120
MAX_RETRIES = 2
CHUNK_TOKENS = 800   # 每块输入上限
NUM_CTX = 4096       # 够一块用：800 input + thinking + output

STOP_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]

SYSTEM_PROMPT = """你是一个文本清洗助手。请对以下网页爬取的文章片段进行清洗：
1. 删除所有网页导航元素（首页、登录、注册、侧边栏等）
2. 删除广告、推荐、版权声明、作者署名等非正文内容
3. 删除重复的标题行
4. 保留文章的完整正文内容，包括标题、段落、列表、代码块
5. 不要改写或总结原文，只做清洗

直接输出清洗后的纯正文，不要加任何解释。"""

enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(enc.encode(text))


def split_into_chunks(text: str) -> list[str]:
    """按段落切块，每块不超过 CHUNK_TOKENS token，段落不拆断。"""
    paragraphs = re.split(r"\n\n+", text)
    chunks = []
    current_parts = []
    current_tokens = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        t = count_tokens(para)
        if current_tokens + t > CHUNK_TOKENS and current_parts:
            chunks.append("\n\n".join(current_parts))
            current_parts = [para]
            current_tokens = t
        else:
            current_parts.append(para)
            current_tokens += t

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


def call_qwen(text: str, chunk_idx: int, total_chunks: int) -> str | None:
    t0 = time.time()
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "stream": False,
        "options": {
            "temperature": 0.1,
            "stop": STOP_TOKENS,
            "num_ctx": NUM_CTX,
            "num_predict": 2048,
        },
    }
    for attempt in range(MAX_RETRIES + 1):
        try:
            print(f"    chunk {chunk_idx+1}/{total_chunks} ({count_tokens(text)} tokens) sending...", end=" ", flush=True)
            resp = requests.post(OLLAMA_URL, json=payload, timeout=TIMEOUT)
            resp.raise_for_status()
            content = resp.json()["message"]["content"].strip()
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            for tok in STOP_TOKENS:
                content = content.replace(tok, "")
            content = content.strip()
            print(f"done ({time.time()-t0:.1f}s, {len(content)} chars out)")
            return content
        except Exception as e:
            if attempt < MAX_RETRIES:
                print(f"retry {attempt+1}...")
                time.sleep(2)
            else:
                print(f"ERROR: {e}")
                return None


def clean_article(text: str) -> str | None:
    chunks = split_into_chunks(text)
    cleaned_parts = []
    for i, chunk in enumerate(chunks):
        result = call_qwen(chunk, i, len(chunks))
        if result is None:
            return None
        cleaned_parts.append(result)
        time.sleep(REQUEST_INTERVAL)
    return "\n\n".join(cleaned_parts)


def load_done_ids() -> set:
    if not OUTPUT_FILE.exists():
        return set()
    done = set()
    with open(OUTPUT_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    return done


def main():
    articles = []
    with open(INPUT_FILE, encoding="utf-8") as f:
        for line in f:
            articles.append(json.loads(line))

    done_ids = load_done_ids()
    todo = [a for a in articles if a["id"] not in done_ids]
    print(f"Total: {len(articles)} | Done: {len(done_ids)} | Todo: {len(todo)}")

    dropped = 0
    with open(OUTPUT_FILE, "a", encoding="utf-8") as out:
        for i, article in enumerate(todo):
            chunks = split_into_chunks(article["text"])
            print(f"[{i+1}/{len(todo)}] {article['id']} ({len(chunks)} chunks) ...", end=" ", flush=True)
            cleaned_text = clean_article(article["text"])
            if cleaned_text is None:
                print("SKIP (error)")
                continue
            if len(cleaned_text) < 200:
                print(f"DROP ({len(cleaned_text)} chars)")
                dropped += 1
                continue
            article["text"] = cleaned_text
            out.write(json.dumps(article, ensure_ascii=False) + "\n")
            out.flush()
            print(f"OK ({len(cleaned_text)} chars)")

    cleaned = []
    with open(OUTPUT_FILE, encoding="utf-8") as f:
        for line in f:
            cleaned.append(json.loads(line))

    with open(PREVIEW_FILE, "w", encoding="utf-8") as pf:
        for a in cleaned[:5]:
            pf.write(f"=== [{a['source']}] {a['title'][:60]} ===\n")
            pf.write(f"{a['text'][:500]}\n")
            pf.write("---\n\n")
        total_chars = sum(len(a["text"]) for a in cleaned)
        pf.write(f"Total: {len(cleaned)} articles (dropped {dropped} short)\n")
        pf.write(f"Total chars: {total_chars:,} | Avg: {total_chars // max(len(cleaned), 1):,}/article\n")

    print(f"\nDone: {len(cleaned)} articles -> {OUTPUT_FILE}")
    print(f"Preview -> {PREVIEW_FILE}")

    if INPUT_FILE.exists():
        INPUT_FILE.unlink()
        print(f"Deleted: {INPUT_FILE}")


if __name__ == "__main__":
    main()
