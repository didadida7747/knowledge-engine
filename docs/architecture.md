# 架构设计文档

## 一图流

```
┌────────────── 数据源层（四库，只读） ──────────────┐
│ 豆包知识库        Obsidian 笔记   个人资源库  找实习 │
│ content.json      *.md (1080)     *.md (33)   *.md(68)│
│ 634 篇+plain字段  frontmatter解析  目录即分类  git仓库 │
└──────┬───────────────┬──────────────┬──────────────┘
       └────── loaders.py ──────┬──────┘
                        DocRecord（统一结构）
                        doc_id / source / title / category
                        path / url / text / content_hash
                                │
                    chunker.py 标题感知分块
                    (600字 · overlap 120 · 窗口带标题锚点)
                                │
              ┌─────────────────┴──────────────────┐
              ▼                                    ▼
      store.py (SQLite)                    vector.py (ChromaDB)
      docs/chunks/meta 表                  chunks 集合 · cosine 空间
      content_hash → 增量 diff             fastembed bge-small-zh-v1.5
      tokens 列缓存 jieba 分词             ONNX · 512 维 · CPU 毫秒级
              │                                    │
              └────────────┬───────────────────────┘
                           ▼
              retriever.py HybridRetriever
              BM25 路 (rank_bm25 + jieba 搜索引擎分词)
              向量路 (ChromaDB HNSW cosine)
                  → RRF 融合  score = Σ 1/(k + rank)
                  → bge-reranker-base 交叉编码器重排（可选）
                  → 引用拼装（title/source/url/snippet）
                           │
             ┌─────────────┼──────────────┐
             ▼             ▼              ▼
        FastAPI 服务    CLI (ke)     eval_runner
        /search /ask    search/ask   Recall@5 · MRR@10 · nDCG@5
        /stats /admin   serve/build  四策略对比报告
```

## 关键设计决策

### 1. 为什么吃 content.json 而不是直接扫豆包库目录

手机站构建产物 `content.json` 已经做了：标题/分类/源文件映射齐全、
`plain` 字段是剥好 markdown 的纯文本（分块质量高于二次解析）、
634 篇一次 IO 全量读入。**下游数据已经洗过一遍，不要重复洗**——
这也是工程上"复用现有流水线资产"的直接体现。

### 2. 增量更新：content_hash diff，而不是mtime

`DocRecord.content_hash()` = sha1(title + 规范化空白后的正文)。
mtime 会因为同步工具/复制粘贴误判；正文哈希才等价于"检索结果会不会变"。
指纹机制：分块参数或 embedding 模型一变（fingerprint 不匹配），
自动升级为全量重建，防止新旧向量空间混存。

### 3. 混合检索为什么要 RRF 而不是加权分数

BM25 分数无上界、cosine 相似度在 [0,1]，直接加权需要调归一化。
Reciprocal Rank Fusion 只用名次：`score = Σ 1/(60 + rank)`，
两路都命中的文档自然领先，单路命中也有保底分。k=60 是
TREC 认证过的鲁棒默认值，无需调参。

### 4. 重排（Cross-Encoder）为什么只排 top 12

双塔（bi-encoder）检索是把 query 和文档各自编码后算相似度，
牺牲精度换吞吐；交叉编码器把 (query, doc) 拼一起过模型，
精度高一个档次但是 O(n) 次前向。所以标准管线是：
**双路宽召回（top30×2）→ RRF 融合 → 交叉编码器只精排 top 12**。

### 5. 引用（citation）设计：元数据跟着 chunk 冗余走

每个 chunk 在 SQLite 里冗余 title/source/category/path/url，
检索命中即拼引用，不回查 docs 表。问答的 system prompt 强约束
"只依据资料回答，标注 [n]，找不到就说找不到"，并把回答中
实际引用的编号过滤回传——避免"引用了但没说"的假溯源。

### 6. 豆包库跳转链接的生成

手机站是 hash 路由（`#/doc/<id>`，从 template.html 的
`location.hash` 解析逻辑确认），所以引用 URL =
`KE_DOUBAO_SITE_URL + '#/doc/' + doc_id`，配置可改，
不写死任何域名。

### 7. 一致性自愈（向量对账）

每次构建结尾做一次对账：SQLite 全部 chunk_id 集合 − Chroma 已有 id 集合
= 缺失向量，全部重嵌。覆盖三种真实发生过的事故：构建进程被杀
（SQLite 已写、向量只嵌了一半）、Chroma HNSW 头文件损坏（自动重建
空集合并全量补嵌）、内容变更文档的陈旧向量（变更文档先删 Chroma
旧向量再重写）。代价是一次 collection.get 全量 id 扫描（7.8 万块秒级）。

## 踩坑实录（面试可讲）

1. **Python 3.12 + chromadb 在 Windows 双双段错误**：
   chroma-hnswlib 的 cp312 wheel 在 DllMain 阶段访问违例；
   chromadb 1.x 的 Rust 后端 upsert 同样崩。faulthandler 逐层
   定位后锁死 `py3.11 + chromadb 0.5.23 + onnxruntime 1.20.1`
   组合，pyproject 里留了注释防止后人"顺手升级"再崩。
2. **onnxruntime 1.31 / 1.22 崩、1.20.1 好**：最小 PATH 排除了
   显卡驱动 DLL 污染后，确认为版本本身与该机器环境不兼容，
   降级解决。教训：Windows 上原生扩展的版本矩阵必须实测。
3. **安装副本的"项目根"算错**：config.py 原本用
   `parents[2]` 推项目根——源码树（src/knowledge_engine/）下没错，
   但 pip 安装副本在 `.venv/Lib/site-packages/` 下层级不同，
   整个索引被写进 `.venv/Lib/store`。改为向上遍历找
   `pyproject.toml`，并配上说明注释。
4. **Git Bash 中文路径静默哑火**：同一句 `rm -rf "D:/02-项目/..."`
   时灵时不灵（编码在 UTF-8/GBK 间漂移），乱码路径删了个寂寞，
   还让"chroma 已删除"的判断全错。对策：凡中文路径的文件操作
   一律走 Python（os/shutil），不信任 shell 内建命令。
5. **chromadb 导入即连 posthog 遥测**：境内网络下 import 挂死数分钟。
   必须在 import 前设 `ANONYMIZED_TELEMETRY=False`（代码里已 setdefault）。
6. **中文路径 + editable install**：hatchling 的 editable `.pth`
   写 UTF-8 路径，site.py 按本地编码读会静默丢弃该行——
   包能 `pip list` 但 import 失败。常规安装 + pytest `pythonpath`
   指向 src 绕过。
7. **SQLite 保留字**：`order` 是保留字，建表即语法错误，改名 `seq`。
8. **分块器标题锚点**：正则 `^(#{1,6})\s+` 的 group(0) 只含 `# `，
   标题文本要单独捕获；滑窗切长节时每个窗口补回所属标题，
   否则第 2、3 窗丢失主题语境。

## 性能实测（i7-HX + RTX 4060 笔记本，纯 CPU 推理）

- fastembed bge-small-zh-v1.5：600 字/块约 **24 chunks/s**
  （线程数无收益，单批 64 已饱和）→ 全量 7.8 万块约 1 小时（一次性）
- 增量更新：无变化时约 **8 秒**（全库哈希 + 对账），改一篇重嵌一篇
- BM25 重建：7.8 万块 tokens 全量入内存约 2 秒（tokens 已缓存进 SQLite）
- 模型常驻内存：bge-small 约 300 MB；重排模型另需约 600 MB

### 9. 独立性复盘：信噪比是第一性问题（三层治理）

把自己当用户跑了几次真实检索后发现的最大问题，不是缺功能，而是**转写淹没知识**：
78,683 块中 74,077 块（94%）来自 Obsidian，其中相当比例是 `工作流2-聊天记录整理/02-转换后/`
下的 AI 会话转录。转写的特征是**关键词密度极高**（一段对话把同一词反复说许多遍），
在 BM25 和向量两路都占便宜——实测"幽门螺杆菌怎么办"，前两名全是转写，
真正的知识文档 d407 没进前二。

第一版只用路径 glob ×0.6 补丁，被指出"列了痛点没解决"。最终为三层机制：

- **L1 来源权重 / L2 路径惩罚**（廉价先验）：配置化乘数，覆盖已知目录；
- **L3 语域打分**（`quality.register_score`，泛化解）：从文本特征（对话标记行密度、
  人称指令词每千字密度、session 指纹）算出"像不像转录"∈[0,1]，任意新目录零配置生效。
  全库扫描校准：策划三类语料（豆包/资源库/找实习）**0% 误伤**（均分 0.05-0.10），
  是保守而精准的信号；
- **MMR 多样性**（Carbonell & Goldstein 1998）：用缓存的分词 Jaccard 做分散度，
  同时抑制"转写近重复"与"单篇相邻块霸榜"。对抗测试：单篇重复 80 次霸占 top-3，
  λ=0.5 后分散到三篇；
- **让深度可见**：`/search` 返回管线 trace（两路召回→融合→加权→MMR→噪声占比），
  /ui 渲染管线徽章 + 本库直答卡（top-3 命中按查询词重叠度选摘录），
  `ke explain` 展示一次检索的分词与两路原始分×权重。

三轮迭代轨迹（同一 28 题评测集、同一索引，每轮对抗测试先行）：
最优 Recall@5 0.321 → 0.429 → **0.464（+45%）**，最优 MRR@10 0.283 → 0.309 → **0.335（+18%）**。
诚实标注两点：①噪声列在新机制下是"降权覆盖率"诊断，非错误率；②语域打分在真实语料上
是温和信号（Obsidian 均分仅 0.114），转写检测主力仍是路径先验 + MMR——不夸大单层贡献。
另一个意外发现：交叉编码器重排的噪声占比是混合的 2 倍以上（0.757 vs 0.243/0.671），
**逐对打分器同样是关键词密度的俘虏**，重排默认关闭再添独立证据。

### 9.5 第四轮：miss 归因驱动的 v2 分块（指标跳变最大的一轮）

对 dev 集 14 个未命中逐案归因（`eval/miss_analysis.md`），锁定四个机制问题并修复：

1. **标题不进块文本**（最大根因）：豆包 loader 只索正文，"数据备份 3-2-1 方案"这类
   标题即内容的查询在正文里无词可匹配。修复：分块 v2 每块加「文档标题｜小节」上下文头，
   `CHUNKER_VERSION` 进指纹强制重嵌——分块代码变更不失效指纹是审查指出的混存风险；
2. 语域打分漏掉提示词开场（`你是调研员`/`任务：`/`请用`），两轮补特征；
3. `3-2-1` 分词切出纯标点 `-` 入索引，tokenize 过滤无字母/汉字碎片；
4. golden 同族标注修正（父指南/精华卡/父分类文档算命中）——评测口径本身也要迭代。

结果（同一 dev 集）：混合 Hit@5 0.393 → **0.929**、MRR 0.313 → **0.689**，未命中 14→2；
held-out 同步 0.5 → 0.833（诊断在 dev、收益在 held-out 兑现，机制而非过拟合）。
v2 块上重排质量首次转正（MRR 0.769），top-N(10)+384 截断把 held-out P50 压到 1.47s，
但默认仍关闭——质量/延迟的取舍留给使用场景。
方法论沉淀：见知识库《AI协作-痛点闭环方法论》与《知识引擎-双库自愈与评测驱动取舍》。

### 10. 设计借鉴溯源（开源项目的闪光点怎么落地的）

| 来源 | 它的亮点 | 本项目的取舍 |
|---|---|---|
| LlamaIndex parent-document / sentence-window | small-to-big：小块检索准、大块上下文全 | 不在索引期建父子结构，**服务层窗口扩展**（命中块 ±1 邻块拼 parent）：索引零重建，问答证据与前端原文预览共用同一窗口 |
| kotaemon / RAGFlow 引用溯源 UI | 点击引用看原文高亮 | /ui `<details>` 原文抽屉 + query 词 `<mark>` 高亮，纯前端零依赖 |
| khoj / Smart Connections 相关推荐 | 知识库里的"相似笔记" | `/related`：文档代表块向量近邻。**踩过一个坑**：用首块做种子，豆包库首块常是元信息头，推荐跑题；改为"前 5 块取最长"，同域命中率立刻上来 |
| GPTCache 语义缓存 | 相似 query 直接复用结果 | 精确 LRU 之下再加一层向量近邻缓存；阈值 0.97 保守默认关——GPTCache 低阈值的误命中是出名的 |
| QAnything 两阶段检索 | embedding 召回 + rerank 精排 | 已实现但**评测判负**默认关（见 eval/report.md），开关保留 |
| AutoRAG / RAGAS 质量门 | 评测进 CI | `ke eval --gate`：MRR 回退 >10% 退出码 1，挂进 weekly_update 即可 |

取舍总原则：**亮点必须能在"本地 CPU、离线、单机文件库"约束下落地才算数**——
GraphRAG、RAPTOR 这类需要索引期 LLM 的方案进了扩展路线而不是代码。

## 扩展路线（诚实标注：未实现，方向明确）

- ~~流式问答~~：已实现（/ask/stream，SSE：evidence → delta* → done）
- ~~查询缓存与热点分析~~：已实现（进程内 LRU + SQLite 查询日志 + /stats/trending）
- ~~内置搜索页~~：已实现（GET /ui 单文件 HTML）
- 向量库上量：ChromaDB 换 server 模式或 Qdrant/pgvector（接口已隔离在 vector.py）
- 评测扩容：golden set 28 题人工 + `scripts/gen_questions.py` LLM 自动扩容；LLM-as-judge 评分
- 多轮对话：/ask 带 history 上下文
- 多模态：PDF 截图表格、图片 alt 文本入索引
