"""
规则预清洗：去除网页导航残留、广告、重复标题等，为 Qwen 二次清洗做输入。

输入：data/raw_texts.jsonl
输出：data/rule_cleaned_texts.jsonl
"""

import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
INPUT_FILE = DATA_DIR / "raw_texts.jsonl"
OUTPUT_FILE = DATA_DIR / "rule_cleaned_texts.jsonl"

NAV_PATTERNS = [
    r"^(首页|登录|注册|立即注册|去发布|备案|控制台|社区|文档)\s*$",
    r"^.*(登录|注册)\s*$",
    r"^(文档\s+备案\s+控制台|登录\s+立即注册).*",
    r"^(AI\s*(大模型|案例|评测)|动手实验室|Agent\s*评测集|学习中心).*",
    r"^(阅读|点赞|收藏|分享|评论|关注|举报|投诉)[\d\s]*$",
    r"^阅读量\d+.*",
    r"^\d+\s*(阅读|浏览|评论|点赞|收藏|分享).*",
    r"^.*于\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}发布$",
    r"^\d{4}-\d{2}-\d{2}\s+\d+\s*阅读\d+分钟$",
    r"^(上一篇|下一篇|相关推荐|猜你喜欢|热门文章|最新文章).*",
    r"^(版权声明|本文链接|原文链接|转载请|本文是博主).*",
    r"^(CC \d\.\d|BY-SA|版权协议).*",
    r"^(标签|Tags|文章标签)[:：].*",
    r"^https?://\S+$",
    r"^.{1,6}(博客|博客园|CSDN|掘金|公众号同名)\s*$",
    r"^(公众号同名|关系型数据库NoSQL|去发布)\s*$",
    r"^.{1,3}$",
    r"^.*[-–—]\s*(掘金|CSDN博客|博客园|知乎|少数派|36氪|虎嗅|火山引擎)\s*$",
    r"^.*[-–—]\s*(文章|开发者社区)\s*[-–—].*$",
    r"^posted\s*@.*$",
    r"^博客园©.*$",
    r"^关注关注$",
    r"^收藏觉得还不错.*$",
    r"^打赏打赏.*$",
    r"^扫码关注.*$",
    r"^关注作者$",
    r"^\u200b.*",  # zero-width space lines (CSDN)
]
NAV_RE = [re.compile(p) for p in NAV_PATTERNS]

HTML_ENTITIES = {
    "&#xff0c;": "，", "&#xff1b;": "；", "&#xff1a;": "：",
    "&#xff01;": "！", "&#xff08;": "（", "&#xff09;": "）",
    "&#x27;": "'", "&amp;": "&", "&lt;": "<", "&gt;": ">",
    "&quot;": '"', "&nbsp;": " ",
}


def clean_text(text: str) -> str:
    for entity, char in HTML_ENTITIES.items():
        text = text.replace(entity, char)
    text = re.sub(r"&#x?[0-9a-fA-F]+;", "", text)
    # Remove zero-width spaces
    text = text.replace("\u200b", "")

    lines = text.split("\n")
    cleaned = []
    seen_lines = set()

    for line in lines:
        line = line.strip()
        if not line:
            if cleaned and cleaned[-1] != "":
                cleaned.append("")
            continue
        if line in seen_lines:
            continue
        seen_lines.add(line)
        if any(p.match(line) for p in NAV_RE):
            continue
        if re.match(r"^[-—=\s]+$", line):
            continue
        cleaned.append(line)

    result = "\n".join(cleaned).strip()
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result


def main():
    with open(INPUT_FILE, encoding="utf-8") as f:
        articles = [json.loads(line) for line in f]

    cleaned = []
    for a in articles:
        text = clean_text(a["text"])
        if len(text) < 200:
            continue
        a["text"] = text
        cleaned.append(a)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for a in cleaned:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

    print(f"Rule-cleaned: {len(cleaned)}/{len(articles)} -> {OUTPUT_FILE}")
    total_chars = sum(len(a["text"]) for a in cleaned)
    print(f"Total chars: {total_chars:,} | Avg: {total_chars // len(cleaned):,}/article")


if __name__ == "__main__":
    main()
