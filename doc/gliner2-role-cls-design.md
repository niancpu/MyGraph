# GLiNER2 + GLiREL 关系抽取对比实验 — 执行设计文档

对应分支：`design/pure-graph-pipeline`

状态：设计更新中（2026-03-21）

## 核心问题

在同一批数据上对比 LLM、GLiNER2、GLiREL 三者的关系抽取能力：
1. GLiNER2（205M 参数 encoder）能否 zero-shot 分类出实体在文档片段中的语义角色（8 类）
2. GLiREL（~400M 参数 encoder）能否 zero-shot 分类出实体之间的篇章逻辑关系（简化版 7 大类）

## 背景与动机

纯图 pipeline 方案（`doc/pure-graph-pipeline-design.md`）需要两种关系判断能力：

- **实体-文档片角色分类**：判断实体在文档片段中充当什么语义角色（agent、subject、driver 等）
- **实体-实体关系分类**：判断两个实体之间的篇章逻辑关系（因果、转折、条件等）

经官方文档调研确认的技术现实：
- **GLiREL** 是句子级模型，专做实体对语义关系，可以接受预提取的实体 span 作为输入。但其训练数据是事实关系（parent_of、located_in），能否零样本迁移到篇章逻辑关系未知
- **GLiNER2** 的关系抽取（`extract_relations`）不能接受预指定实体，必须从原文自己找 span。但其 classification API 可以接受预提取实体，适合做实体-文档片角色分类
- **LLM 提取实体时隐式完成共指消解**，无需 Maverick 等独立共指消解步骤

## 高判断区决策（已由设计者与人工拍板）

1. **不测试文档片之间的关系** — 人工判断文档片间关系在纯图 pipeline 中非必需
2. **8 类语义角色分类体系** — 人工设计，覆盖核心对象/逻辑推演/评价标尺/外围环境四层
3. **Ground truth 由 Qwen 9B 标注** — 非人工标注，接受 Qwen 标注质量作为基准
4. **判断标准**：F1 > 0.7 可用，0.5-0.7 部分可用（高置信度采纳+LLM兜底），< 0.5 不可用

## 语义角色分类体系（8 类）

| 层级 | Category | 含义（实体在文本片段中充当...） |
|------|----------|-------------------------------|
| 核心对象 | `agent` | 发起动作、提出观点或做出决策的人/机构 |
| 核心对象 | `subject` | 被讨论、被评价、被选择或被否决的核心对象/方案 |
| 逻辑推演 | `driver` | 促发讨论或决策的主观动机或直接导火索 |
| 逻辑推演 | `constraint` | 决策必须遵循的客观边界、红线或物理限制 |
| 逻辑推演 | `target` | 动作或决策希望达成的最终目的或未来理想状态 |
| 评价标尺 | `criterion` | 用来衡量 Subject 好坏的具体维度或标尺 |
| 评价标尺 | `risk` | 实施方案可能带来的负面代价、隐患或对立面 |
| 外围环境 | `context` | 时间、空间、行业趋势等舞台信息，不直接参与决策链 |

## 任务清单

所有脚本位于 `experiments/gliner2-role-cls/scripts/`，数据位于 `experiments/gliner2-role-cls/data/`。

### Task 0：环境准备

- 安装 Ollama，导入本地 Qwen 模型
- `pip install gliner2 gliner glirel pandas plotly networkx pyvis`
- 验证 Ollama API 可用：`curl http://localhost:11434/api/generate -d '{"model":"qwen3.5:9b","prompt":"hello"}'`
- 验证 GLiNER2 可加载：`python -c "from gliner2 import GLiNER2; m = GLiNER2.from_pretrained('fastino/gliner2-base-v1'); print('OK')"`

完成标准：两个模型均可正常调用，无报错。

> ⚠️ 此处需人工决策：Ollama 中 Qwen 模型的确切名称取决于人工导入时的命名。脚本中使用 `MODEL_NAME` 常量，执行者需在导入后确认并填入。

### Task 1：Qwen 清洗（`scripts/qwen_clean.py`）

输入：`data/raw_texts.jsonl`（138 篇，71 万字）
输出：`data/cleaned_texts.jsonl`

完成标准：
- 输出文件每行一个 JSON，schema 与输入一致（`id`, `source`, `title`, `text`, `url`）
- `text` 字段已去除网页导航残留、广告、重复标题、HTML 实体
- 丢弃清洗后 < 200 字的文章
- 生成 `data/preview_qwen_cleaned.txt`，前 5 篇各展示前 500 字，供人工抽检

### Task 2：Tokenizer 切片（`scripts/slice.py`）

输入：`data/cleaned_texts.jsonl`
输出：`data/chunks.jsonl`

完成标准：
- 每行一个 JSON：`{"chunk_id": str, "article_id": str, "text": str, "char_offset": int}`
- 切片策略：按段落（`\n\n`）分割，单段 > 400 字则按句号切分，单段 < 100 字则与下段合并
- 目标：每片段 100-400 字（硬上限 400 字，为 GLiREL 512 token 预算预留 ~100 token 给关系标签和实体名）
- 生成 `data/chunk_stats.txt`：总片段数、平均长度、长度分布直方图数据

### Task 3：Qwen 标注 ground truth（`scripts/qwen_label.py`）

输入：`data/chunks.jsonl`
输出：`data/ground_truth.jsonl`

完成标准：
- 每行一个 JSON：`{"chunk_id": str, "text": str, "entities": [{"entity": str, "category": str}], "relations": [{"head": str, "tail": str, "relation": str}]}`
- `category` 必须是 8 类语义角色之一（小写）
- `relation` 必须是 7 大类之一（小写）：`causal`, `adversative`, `conditional`, `temporal`, `evaluative`, `purposive`, `attributive`
- `sub_relation` 必须是对应大类下的 3 个子类之一（小写），如 causal 下为 `direct_cause`, `compromise_cause`, `counterfactual`
- 每个 chunk 标注 3-8 个实体 + 对应的语义角色（prompt 中约束）
- 每个 chunk 标注实体之间的关系（仅标注文本中有明确逻辑关联的实体对，不强制穷举）
- 生成 `data/label_stats.txt`：总样本数、各 category 分布、各 relation 分布、每 chunk 平均实体数/关系数

### Task 4a：GLiNER2 角色分类（`scripts/gliner2_classify.py`）

输入：`data/ground_truth.jsonl`
输出：`data/gliner2_predictions.jsonl`

完成标准：
- 每行一个 JSON：`{"chunk_id": str, "entity": str, "gt_category": str, "pred_category": str, "confidence": float}`
- 对 ground_truth 中每个 `(entity, chunk)` 对，用 GLiNER2 做 zero-shot 分类
- `confidence` 为 GLiNER2 对预测 category 的置信度分数

### Task 4b：GLiREL 关系分类（`scripts/glirel_classify.py`）

输入：`data/ground_truth.jsonl`
输出：`data/glirel_predictions.jsonl`

分类策略：两次前向传播，层级式分类
- **Pass 1**：喂 7 个大类关系标签，判断实体对属于哪个大类（7 选 1）
- **Pass 2**：只喂命中大类下的 3 个子类标签，判断具体子类（3 选 1）
- 理由：一次性喂 21 个标签会吃掉 ~315 tokens，文本空间不够；且 GLiREL 论文指出 label 数量增加会降低零样本性能。两次分类每次判别空间小，准确率更高

完成标准：
- 每行一个 JSON：`{"chunk_id": str, "head": str, "tail": str, "gt_relation": str, "gt_sub_relation": str, "pred_relation": str, "pred_sub_relation": str, "pass1_confidence": float, "pass2_confidence": float}`
- 对 ground_truth 中每个 `(head, tail, chunk)` 三元组，用 GLiREL 做两次零样本关系分类
- 记录因 512 token 限制被截断的样本数量

> ⚠️ 此处需人工决策：GLiREL 的 relation label 需要附带自然语言描述（如 `"causal": "One entity causes or leads to another"`）。描述的措辞直接影响零样本分类效果，执行者需在 Task 4b 开始前先用 10 个样本测试不同描述措辞。

### Task 5：对比与可视化（`scripts/visualize.py`）

输入：`data/gliner2_predictions.jsonl`, `data/glirel_predictions.jsonl`
输出：`results/` 目录下所有可视化产物

完成标准：
- `results/gliner2_confusion_matrix.html` — 8×8 混淆矩阵热力图（Plotly），GLiNER2 角色分类
- `results/glirel_confusion_matrix.html` — 7×7 大类混淆矩阵 + 21×21 子类混淆矩阵热力图（Plotly），GLiREL 关系分类
- `results/metrics.json` — 三个维度的 precision / recall / F1（per-class + macro/weighted）：GLiNER2 角色分类、GLiREL 大类分类、GLiREL 子类分类
- `results/confidence_dist.html` — 两个模型的置信度分布图，按正确/错误分组
- `results/graph_sample.html` — 随机抽 3 篇文章的图谱可视化（PyVis），节点=实体+文档片，边=预测角色+预测关系，颜色编码
- `results/summary.txt` — 总结实验结论，附关键数字，分别给出 GLiNER2 和 GLiREL 的结论

## 接口契约

### 数据格式

#### `raw_texts.jsonl`（已有）
```json
{"id": "juejin_0001", "source": "juejin", "title": "...", "text": "...", "url": "..."}
```

#### `cleaned_texts.jsonl`（Task 1 输出）
```json
{"id": "juejin_0001", "source": "juejin", "title": "...", "text": "清洗后的纯正文", "url": "..."}
```

#### `chunks.jsonl`（Task 2 输出）
```json
{"chunk_id": "juejin_0001_c003", "article_id": "juejin_0001", "text": "文档片段文本", "char_offset": 1234}
```

#### `ground_truth.jsonl`（Task 3 输出）
```json
{
  "chunk_id": "juejin_0001_c003",
  "text": "文档片段文本",
  "entities": [
    {"entity": "Redis", "category": "subject"},
    {"entity": "团队", "category": "agent"},
    {"entity": "性能", "category": "criterion"}
  ],
  "relations": [
    {"head": "Redis", "tail": "性能", "relation": "evaluative", "sub_relation": "advantage"},
    {"head": "团队", "tail": "Redis", "relation": "adversative", "sub_relation": "contrast"}
  ]
}
```

#### `gliner2_predictions.jsonl`（Task 4a 输出）
```json
{"chunk_id": "juejin_0001_c003", "entity": "Redis", "gt_category": "subject", "pred_category": "subject", "confidence": 0.87}
```

#### `glirel_predictions.jsonl`（Task 4b 输出）
```json
{"chunk_id": "juejin_0001_c003", "head": "Redis", "tail": "性能", "gt_relation": "evaluative", "gt_sub_relation": "advantage", "pred_relation": "evaluative", "pred_sub_relation": "advantage", "pass1_confidence": 0.72, "pass2_confidence": 0.85}
```

### 外部依赖接口

#### Ollama API（Task 1, 3）

```
POST http://localhost:11434/api/chat
Content-Type: application/json

{
  "model": "MODEL_NAME",
  "messages": [
    {"role": "system", "content": "系统提示"},
    {"role": "user", "content": "用户输入"}
  ],
  "stream": false,
  "options": {"temperature": 0.1}
}

响应: {"message": {"content": "模型输出"}, ...}
```

- `stream: false` 确保一次性返回完整响应
- `temperature: 0.1` 降低随机性，提高标注一致性
- 超时设置 60s，单次请求失败重试 2 次

#### GLiNER2 API（Task 4）

```python
from gliner2 import GLiNER2

extractor = GLiNER2.from_pretrained("fastino/gliner2-base-v1")

# 方案 A：用 classification schema（推荐，直接输出 category）
schema = extractor.create_schema()
schema = schema.classification(
    "semantic_role",
    "agent", "subject", "driver", "constraint",
    "target", "criterion", "risk", "context"
)

# 对每个 (entity, chunk) 对，构造输入文本
input_text = f"实体「{entity}」在以下文本中的语义角色：\n{chunk_text}"
result = extractor.extract(input_text, schema)
# result["semantic_role"] → 预测的 category
```

> ⚠️ 此处需人工决策：GLiNER2 的 classification 接口是否返回置信度分数，以及输入文本的最佳构造方式，需要执行者在 Task 4a 开始前先做小规模测试（10 个样本）。如果 classification 接口不返回置信度，改用 `predict_entities` 接口将 8 个 category 作为 entity label，取 score 最高的作为预测结果。

#### GLiREL API（Task 4b）

```python
from gliner import GLiNER
from gliner.multitask import GLiNERRelationExtractor

model = GLiNER.from_pretrained("knowledgator/gliner-multitask-v1.0")
relation_extractor = GLiNERRelationExtractor(model=model)

# Pass 1：7 大类关系标签
major_labels = {
    "causal": "One entity causes, leads to, or results in another",
    "adversative": "Contrast, concession, or negation between entities",
    "conditional": "One entity is a precondition, trigger, or constraint for another",
    "temporal": "Temporal ordering or co-occurrence between entities",
    "evaluative": "One entity evaluates, compares advantages/disadvantages of another",
    "purposive": "One entity is the goal, motivation, or expected outcome of another",
    "attributive": "One entity is an attribute, category, or component of another",
}

# Pass 2：每个大类下的 3 个子类标签
sub_labels = {
    "causal": {
        "direct_cause": "Direct causation where A directly leads to B",
        "compromise_cause": "A compromise or trade-off that leads to choosing B",
        "counterfactual": "If A had not happened, B would not have occurred",
    },
    "adversative": {
        "concession": "Despite A, B still holds true",
        "contrast": "A and B are compared as opposing alternatives",
        "negation": "A negates or denies B",
    },
    # ... 其余 5 个大类的子类同理
}

# 执行流程
pass1_results = relation_extractor.extract(chunk_text, relation_types=major_labels)
for head, tail, major_rel, score1 in pass1_results:
    pass2_results = relation_extractor.extract(
        chunk_text, relation_types=sub_labels[major_rel]
    )
    # pass2_results 给出子类 + score2
```

> ⚠️ 此处需人工决策：GLiREL 的 `GLiNERRelationExtractor` 接口是否支持传入预提取的实体 span（而非让它自己做 NER），需要执行者在 Task 4b 开始前验证。如果不支持，改用 GLiREL 原生库 `glirel` 的接口。

## Prompt 模板

### Task 1：Qwen 清洗 prompt

```
你是一个文本清洗助手。请对以下网页爬取的文章进行清洗：
1. 删除所有网页导航元素（首页、登录、注册、侧边栏等）
2. 删除广告、推荐、版权声明、作者署名等非正文内容
3. 删除重复的标题行
4. 保留文章的完整正文内容，包括标题、段落、列表、代码块
5. 修复 HTML 实体（如 &#xff0c; → ，）
6. 不要改写或总结原文，只做清洗

直接输出清洗后的纯正文，不要加任何解释。

---
{raw_text}
```

### Task 3：Qwen 标注 prompt

```
你是一个语义角色和关系标注专家。请完成以下两个任务：

任务一：从文本中抽取 3-8 个关键实体，并标注语义角色。
语义角色分类（必须且只能从以下 8 类中选择）：
- agent: 发起动作、提出观点或做出决策的人/机构
- subject: 被讨论、被评价、被选择或被否决的核心对象/方案
- driver: 促发讨论或决策的主观动机或直接导火索
- constraint: 决策必须遵循的客观边界、红线或物理限制
- target: 动作或决策希望达成的最终目的或未来理想状态
- criterion: 用来衡量好坏的具体维度或标尺
- risk: 实施方案可能带来的负面代价、隐患或对立面
- context: 时间、空间、行业趋势等舞台信息，不直接参与决策链

任务二：标注实体之间的篇章逻辑关系（仅标注文本中有明确逻辑关联的实体对）。
关系类型（必须且只能从以下 7 类中选择）：
- causal: 因果关系（A 导致/引发 B）
- adversative: 转折关系（A 与 B 对比/让步/否定）
- conditional: 条件关系（A 是 B 的前提/触发/约束）
- temporal: 时序关系（A 与 B 有先后/并发/阶段关系）
- evaluative: 评价关系（A 评价 B 的优劣/权衡）
- purposive: 目的关系（A 是 B 的目标/动机/预期结果）
- attributive: 归属关系（A 是 B 的属性/分类/组成部分）

请严格按以下 JSON 格式输出，不要加任何解释：
{"entities": [{"entity": "实体名", "category": "角色类别"}], "relations": [{"head": "实体A", "tail": "实体B", "relation": "关系类型"}]}

---
{chunk_text}
```

## 执行约束

1. **所有脚本必须支持断点续跑** — Qwen 标注可能中途失败，脚本应检测已处理的 chunk_id 并跳过
2. **Ollama 调用加 rate limit** — 每次请求间隔 ≥ 0.5s，避免 OOM
3. **GLiNER2 批量推理** — 尽量用 batch 接口，不要逐条调用
4. **GLiREL 预提取实体** — 优先验证能否传入预提取实体 span；如不支持，让 GLiREL 自己做 NER 后过滤
4. **所有中间数据写入 `data/`**（已 gitignore），所有结果写入 `results/`（已 gitignore）
5. **脚本之间无代码依赖** — 每个脚本独立运行，只通过 JSONL 文件传递数据
6. **编码统一 UTF-8** — 所有文件读写显式指定 `encoding="utf-8"`

## 时间估算（RTX 5060 GPU）

| 步骤 | 预计时间 | 说明 |
|------|---------|------|
| Task 1: Qwen 清洗 | ~20 min | 138 篇 × ~100 output tokens |
| Task 2: 切片 | < 1 min | 纯字符串操作 |
| Task 3: Qwen 标注 | ~1-1.5 h | ~500-1000 chunks × ~120 output tokens（含关系标注） |
| Task 4a: GLiNER2 分类 | ~2 min | encoder 模型，单次前向传播 |
| Task 4b: GLiREL 分类 | ~10 min | 两次前向传播（大类+子类）× 每 chunk 的实体对数 |
| Task 5: 可视化 | < 1 min | 纯计算 |
| **总计** | **~2 小时** | 期间可正常使用电脑 |

## 技术风险

1. **GLiNER2 classification 接口对中文的效果未知** — 模型主要在英文数据上训练，中文 zero-shot 分类可能显著退化。如果 Task 4a 小规模测试 F1 < 0.3，停止实验并报告
2. **GLiREL 对篇章逻辑关系的零样本迁移效果未知** — GLiREL 训练数据是事实关系（parent_of、located_in），我们的 7 大类篇章逻辑关系（causal、adversative 等）是全新的 label 空间。这是本实验最大的未知数
3. **Qwen 标注质量作为 ground truth 的可靠性** — Qwen 9B 量化模型的标注可能有噪声。Task 3 完成后人工抽检 20 个样本，如果错误率 > 30% 需要调整 prompt 或换更大模型
4. **GLiNER2 输入长度限制** — encoder 模型通常有 512 token 限制，长文档片段可能被截断。Task 4a 需要记录被截断的样本比例
5. **GLiREL 句子级退化** — GLiREL 在段落级输入上的关系分类效果可能退化，即使 token 数未超 512 限制。Task 4b 需要按输入长度分桶统计 F1

## 目录结构

```
experiments/gliner2-role-cls/
├── .env                      # Exa API key（已 gitignore）
├── .gitignore
├── pyproject.toml
├── README.md                 # 实验上下文归档
├── scripts/
│   ├── crawl.py              # ✅ 已完成 — 数据爬取
│   ├── clean.py              # ⚠️ 规则清洗（已弃用，被 Task 1 替代）
│   ├── qwen_clean.py         # Task 1 — Qwen 清洗
│   ├── slice.py              # Task 2 — Tokenizer 切片
│   ├── qwen_label.py         # Task 3 — Qwen 标注（实体角色 + 实体关系）
│   ├── gliner2_classify.py   # Task 4a — GLiNER2 角色分类
│   ├── glirel_classify.py    # Task 4b — GLiREL 关系分类
│   └── visualize.py          # Task 5 — 可视化
├── data/                     # 数据目录（已 gitignore）
│   ├── raw_texts.jsonl       # ✅ 已有 — 138 篇原始文章
│   ├── cleaned_texts.jsonl   # Task 1 输出
│   ├── chunks.jsonl          # Task 2 输出
│   ├── ground_truth.jsonl    # Task 3 输出（含实体角色 + 实体关系）
│   ├── gliner2_predictions.jsonl  # Task 4a 输出
│   └── glirel_predictions.jsonl   # Task 4b 输出
└── results/                  # 结果目录（已 gitignore）
    ├── gliner2_confusion_matrix.html
    ├── glirel_confusion_matrix.html
    ├── metrics.json
    ├── confidence_dist.html
    ├── graph_sample.html
    └── summary.txt
```

## 关联文档

- 纯图 pipeline 设计：`doc/pure-graph-pipeline-design.md`
- 主线 pipeline 设计：`doc/pipeline-design.md`
- 决策日志：`doc/decisions.md`
- 实验上下文归档：`experiments/gliner2-role-cls/README.md`
