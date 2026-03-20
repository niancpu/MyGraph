import json, sys, time
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "scripts")

# patch model name for test
import qwen_clean
qwen_clean.MODEL_NAME = "qwen2.5:7b"
from qwen_clean import split_into_chunks, clean_article, count_tokens

articles = [json.loads(l) for l in open("data/rule_cleaned_texts.jsonl", encoding="utf-8")]
a = articles[3]  # cnblogs_0003

chunks = split_into_chunks(a["text"])
print(f"Article: {a['id']} | {len(a['text'])} chars | {count_tokens(a['text'])} tokens | {len(chunks)} chunks")
for i, c in enumerate(chunks):
    print(f"  chunk {i}: {count_tokens(c)} tokens")

print("\nCleaning...")
t = time.time()
result = clean_article(a["text"])
print(f"Time: {time.time()-t:.1f}s | Output: {len(result)} chars")
print()
print(result[:600])
