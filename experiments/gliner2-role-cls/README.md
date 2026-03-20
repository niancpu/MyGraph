# GLiNER2 实体语义角色分类实验

## 实验目标

验证 GLiNER2 能否 zero-shot 分类出**实体在文档片段中的语义角色**（不只是"提及"），从而支持纯图 pipeline 中论证结构的保留。

## 背景

纯图 pipeline 方案（`doc/pure-graph-pipeline-design.md`）的核心假设是：对话产生的所有信息都可以被图结构化表达，包括论证结构。为此需要在实体和文档片段之间建立**带语义角色的边**，而不仅仅是"提及"关系。

### 为什么需要这个实验

原方案设想 GLiREL 统一做三种关系判断，但调研发现：
- GLiREL 是**句子级**模型，不是文档级
- GLiREL 只做**实体对之间的语义关系**（parent、spouse、located_in），不覆盖篇章逻辑关系
- GLiREL 的输入只接受短实体 span，不接受长文档片段

GLiNER2 统一了 NER、关系抽取和**文本分类**到一个 205M 参数模型里，其分类能力可能覆盖我们的需求，但效果待验证。

## 实验设计

### 命题

> 给定 (实体, 文档片) 对，GLiNER2 能否 zero-shot 分类出 8 个语义角色 category 中的正确一个？

### 语义角色分类体系（8 类）

| 层级 | Category | 含义（实体在文本片段中充当...） |
|------|----------|-------------------------------|
| 核心对象 | **Agent** (决策主体) | 发起动作、提出观点或做出决策的人/机构 |
| 核心对象 | **Subject** (标的客体) | 被讨论、被评价、被选择或被否决的核心对象/方案 |
| 逻辑推演 | **Driver** (动机/诱因) | 促发这次讨论或决策的主观动机或直接导火索 |
| 逻辑推演 | **Constraint** (约束/先决条件) | 决策必须遵循的客观边界、红线或物理限制 |
| 逻辑推演 | **Target** (目标/预期) | 动作或决策希望达成的最终目的或未来理想状态 |
| 评价标尺 | **Criterion** (评价指标) | 用来衡量 Subject 好坏的具体维度或标尺 |
| 评价标尺 | **Risk** (风险/代价) | 实施方案可能带来的负面代价、隐患或对立面 |
| 外围环境 | **Context** (宏观背景) | 时间、空间、行业趋势等舞台信息，不直接参与决策链 |

### 边的双层结构（最终目标，本实验只验证粗粒度层）

```
边 {
    category: "agent" | "subject" | "driver" | "constraint" | "target" | "criterion" | "risk" | "context"
    description: "作为资金短缺的直接原因被引用"   // 自由文本，LLM 生成，本实验不涉及
    embedding: [0.12, -0.34, ...]                 // description 的向量，本实验不涉及
}
```

### Pipeline

```
原始文章 (data/raw_texts.jsonl, 已完成爬取)
  │
  ├─ [Step 1] Qwen 清洗 → 去除网页导航残留，提取纯正文
  │
  ├─ [Step 2] Tokenizer 切片 → 按段落/语义切成文档片段
  │
  ├─ [Step 3] Qwen 实体抽取 + 角色标注 → ground truth
  │     输入: 文档片段
  │     输出: [(实体, category)] 列表
  │
  ├─ [Step 4] GLiNER2 分类 → 对同样的 (实体, 文档片) 对做 zero-shot 分类
  │     输入: 文档片段 + 实体 + 8 个 category 标签
  │     输出: 预测 category + 置信度
  │
  └─ [Step 5] 对比 + 可视化
        - 混淆矩阵 / 热力图（8×8）
        - 每类 category 的 precision / recall / F1
        - 置信度分布（区分"确信地对"vs"蒙对的"）
        - 图谱可视化（节点 = 实体 + 文档片，边 = 预测角色，颜色编码）
```

### 规模

- 138 篇文章，约 67 万字（已爬取）
- 切片后预计 500-1000 个文档片段
- 每片段 3-5 个实体
- 最终约 **2000 个 (实体, 文档片, category)** 测试用例

### 模型

| 模型 | 用途 | 运行方式 |
|------|------|---------|
| Qwen3.5-9B-Q4_K_M | 清洗 + 实体抽取 + ground truth 标注 | Ollama（待安装） |
| GLiNER2 (205M) | zero-shot 语义角色分类 | Python 直接推理 |

### 时间估算（5060 GPU）

| 步骤 | 预计时间 | 说明 |
|------|---------|------|
| Qwen 清洗 | ~20 min | 138 篇 × ~100 output tokens |
| Qwen 实体+标注 | ~1-1.5 h | ~2000 样本 × ~80 output tokens |
| GLiNER2 分类 | ~2 min | encoder 模型，单次前向传播 |
| 可视化 | < 1 min | 纯计算 |
| **总计** | **~2 小时** | 期间可正常使用电脑 |

## 当前进展

| 步骤 | 状态 | 产出 |
|------|------|------|
| 数据爬取 | ✅ 完成 | `data/raw_texts.jsonl` (138 篇, 71 万字) |
| 规则清洗 | ⚠️ 效果不佳 | 网页残留去不干净，改用 Qwen 清洗 |
| Ollama 安装 | ⏳ 待执行 | 需要安装后导入本地 gguf |
| Qwen 清洗脚本 | ⏳ 待编写 | |
| 切片脚本 | ⏳ 待编写 | |
| Qwen 标注脚本 | ⏳ 待编写 | |
| GLiNER2 分类脚本 | ⏳ 待编写 | |
| 可视化脚本 | ⏳ 待编写 | |

## 目录结构

```
experiments/gliner2-role-cls/
├── .env                  # Exa API key（已 gitignore）
├── .gitignore
├── pyproject.toml        # 实验依赖
├── README.md             # 本文件
├── scripts/
│   ├── crawl.py          # 数据爬取（Exa API）
│   └── clean.py          # 规则清洗（效果不佳，将被 Qwen 清洗替代）
├── data/                 # 数据目录（已 gitignore）
│   ├── raw_texts.jsonl   # 原始爬取数据
│   └── cleaned_texts.jsonl
└── results/              # 结果目录（已 gitignore）
```

## 判断标准

实验结束后根据结果决定：

| GLiNER2 表现 | 结论 | 后续行动 |
|-------------|------|---------|
| F1 > 0.7 | 可用 | 纯图方案中实体-文档片角色分类交给 GLiNER2 |
| 0.5 < F1 < 0.7 | 部分可用 | 高置信度直接采纳，低置信度 LLM 兜底 |
| F1 < 0.5 | 不可用 | 实体-文档片角色分类回退到 LLM 或规则方案 |

## 关联设计文档

- 纯图 pipeline 设计：`doc/pure-graph-pipeline-design.md`
- 主线 pipeline 设计：`doc/pipeline-design.md`
- 决策日志：`doc/decisions.md`
