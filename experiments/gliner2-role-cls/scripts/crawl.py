"""
数据采集脚本：用 Exa API 搜索并提取论证结构丰富的中文文章。

用法: python scripts/crawl.py
API key 从 .env 文件或环境变量 EXA_API_KEY 读取。
"""

import httpx
import json
import os
import sys
import time
from pathlib import Path
from dataclasses import dataclass, asdict

DATA_DIR = Path(__file__).parent.parent / "data"
OUTPUT_FILE = DATA_DIR / "raw_texts.jsonl"
ENV_FILE = Path(__file__).parent.parent / ".env"

EXA_BASE_URL = "https://exa.chengtx.vip"

# 多领域搜索查询，目标：论证结构丰富的中文文本
QUERIES = [
    # 技术决策（权衡、对比、选型）
    "技术选型 为什么选择 对比分析 权衡",
    "数据库选型 Redis PostgreSQL MySQL 对比 原因",
    "前端框架 React Vue 选择 理由 优缺点",
    "微服务架构 单体架构 迁移 决策 经验",
    "编程语言选择 Go Rust Python 适用场景",
    "云服务选型 AWS 阿里云 成本 性能 对比",
    # 商业分析（决策、战略、复盘）
    "商业模式分析 竞争优势 护城河 策略",
    "创业复盘 融资决策 战略调整 教训",
    "产品策略 用户增长 转化率 优化方案",
    "市场分析 行业趋势 机遇与挑战",
    # 社会评论（观点、论证、利弊）
    "人工智能监管 伦理争议 政策分析",
    "教育改革 利弊分析 不同观点",
    "新能源汽车 发展瓶颈 前景分析",
    "房地产政策 影响分析 多方观点",
    # 科技评测（对比、推荐、评价）
    "手机评测 深度对比 优缺点分析",
    "AI大模型 对比评测 能力分析",
    "笔记本电脑 选购指南 性价比分析",
    "开发工具 IDE对比 效率 体验",
]


@dataclass
class Article:
    id: str
    source: str
    title: str
    text: str
    url: str


def load_api_key() -> str:
    """Load API key from .env file or environment variable."""
    key = os.environ.get("EXA_API_KEY")
    if key:
        return key
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("EXA_API_KEY="):
                return line.split("=", 1)[1].strip().strip("\"'")
    print("Error: EXA_API_KEY not found in .env or environment")
    sys.exit(1)


def search_exa(client: httpx.Client, api_key: str, query: str,
               num_results: int = 8) -> list[dict]:
    """Search Exa and return results with text content."""
    resp = client.post(
        f"{EXA_BASE_URL}/search",
        headers={
            "x-api-key": api_key,
            "Content-Type": "application/json",
        },
        json={
            "query": query,
            "numResults": num_results,
            "type": "auto",
            "contents": {
                "text": {"maxCharacters": 10000},
            },
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("results", [])


def extract_source(url: str) -> str:
    """Extract source name from URL."""
    domain_map = {
        "36kr": "36kr", "sspai": "sspai", "zhihu": "zhihu",
        "thepaper": "thepaper", "geekpark": "geekpark",
        "huxiu": "huxiu", "infoq": "infoq", "juejin": "juejin",
        "pingwest": "pingwest", "ifanr": "ifanr", "csdn": "csdn",
        "cnblogs": "cnblogs", "weixin": "wechat", "mp.weixin": "wechat",
        "baidu": "baidu", "sohu": "sohu", "163.com": "netease",
        "sina": "sina", "toutiao": "toutiao",
    }
    for key, name in domain_map.items():
        if key in url:
            return name
    return "other"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    api_key = load_api_key()

    articles: list[Article] = []
    seen_urls: set[str] = set()

    with httpx.Client() as client:
        for i, query in enumerate(QUERIES):
            print(f"[{i+1}/{len(QUERIES)}] {query[:35]}...")
            try:
                results = search_exa(client, api_key, query)
                added = 0
                for r in results:
                    url = r.get("url", "")
                    if url in seen_urls:
                        continue
                    seen_urls.add(url)

                    text = r.get("text", "")
                    title = r.get("title", "")

                    if len(text) < 300:
                        continue

                    source = extract_source(url)
                    articles.append(Article(
                        id=f"{source}_{len(articles):04d}",
                        source=source,
                        title=title,
                        text=text,
                        url=url,
                    ))
                    added += 1

                print(f"  + {added} articles (total: {len(articles)})")
                time.sleep(0.5)
            except httpx.HTTPStatusError as e:
                print(f"  HTTP error {e.response.status_code}: {e.response.text[:100]}")
                if e.response.status_code == 429:
                    print("  Rate limited, waiting 10s...")
                    time.sleep(10)
            except Exception as e:
                print(f"  Error: {e}")
                continue

    # Write output
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for a in articles:
            f.write(json.dumps(asdict(a), ensure_ascii=False) + "\n")

    print(f"\n{'='*50}")
    print(f"Total: {len(articles)} articles -> {OUTPUT_FILE}")
    from collections import Counter
    dist = Counter(a.source for a in articles)
    for src, cnt in dist.most_common():
        print(f"  {src}: {cnt}")

    # Quick stats
    total_chars = sum(len(a.text) for a in articles)
    avg_chars = total_chars // len(articles) if articles else 0
    print(f"  Total chars: {total_chars:,} | Avg: {avg_chars:,}/article")


if __name__ == "__main__":
    main()
