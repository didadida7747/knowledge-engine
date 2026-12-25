# Knowledge Engine · 四库统一知识引擎

> 把我自己的四个知识库做成一个产品：**1,779 篇文档、80,340 个知识块**，SQLite WAL + ChromaDB + 向量化 BM25（8 万块 Top-30 选排 `0.24 ms`，**69× 加速**）混合检索，
> 交叉编码器重排，每条答案带原文引用和出处跳转，接入现有 VitePress 知识站，随每周流水线增量更新。
> 深度架构审计、安全加固与性能优化实录见 [`docs/REFACTOR_REPORT.md`](docs/REFACTOR_REPORT.md)（64/64 单测全绿）。

## 这是什么

![搜索页实拍：直答卡 + 检索管线徽章 + 高亮结果](docs/screenshot-search.png)

*实机截图：直答卡直接给出答案，管线徽章展示"BM25 30 → 向量 30 → 融合 59 → 加权 59 → MMR"全过程，`/ui` 内置搜索页零依赖。*

个人全库 RAG 检索问答系统。数据源是四个真实在用的知识库：

| 来源 | 规模 | 说明 |
|---|---|---|
| 豆包知识库 | 634 篇 | 手机站构建产物 `content.json`，自带标题/分类/纯文本 |
| Obsidian 笔记 | 1048 篇 | frontmatter 解析、`[[wikilink]]` 还原、`obsidian://` 直达 |
| 个人资源库 | 33 篇 | 方法论 / 资产盘点 |
| 找实习资料 | 61 篇 | 简历指南 / 岗位调研 / 面试资料 |

**合计 1,779 篇 → 80,340 个知识块**（标题感知分块 600 字 / 重叠 120），
全量嵌入一次性 ~59 分钟（fastembed ONNX CPU 22 chunks/s），之后增量更新按需重嵌。

## JD 关键词对照

| JD 关键词 | 在本项目中的实体化 |
|---|---|
| Python | 全栈 Python 3.11，uv 管理依赖，pytest 64 用例（含 25 条安全/并发/灾备防回归锁） |
| RAG | 检索增强生成完整链路：分块→嵌入→检索→重排→引用回答 |
| 向量库 / 向量检索 | ChromaDB 持久化 HNSW（cosine），bge-small-zh-v1.5（ONNX，512 维） |
| BM25 / 搜索 | jieba 搜索引擎分词 + rank_bm25，tokens 缓存进 SQLite |
| FastAPI | /search /ask /stats /admin 全套 REST API + CORS + Pydantic 校验 |
| Docker | Dockerfile + docker-compose（数据源/索引/模型缓存三卷分离） |
| 评测 | 28 题人工标注 golden set，四策略对比 Recall@5 / MRR@10 / nDCG@5 |
| 工程化 | 增量索引（content_hash diff）、一致性自愈、每周计划任务、静态索引导出 |

## 架构（30 秒版）

```
四库 → loaders(统一 DocRecord) → chunker(标题感知+滑窗, 600/120)
     → SQLite(hash diff 增量) + ChromaDB(HNSW cosine)
     → 双路召回 BM25 ∥ 向量 → RRF 融合 → bge-reranker 精排 top12
     → 带引用的答案（手机站锚点 / obsidian:// / file:/// 三种跳转）
```

细节设计、踩坑实录与扩展路线见 [docs/architecture.md](docs/architecture.md)。

## 快速开始

```bash
cd knowledge-engine
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -e .    # 或 pip install .
copy .env.example .env   # 按本机数据源路径填写 KE_* 变量

:: 全量构建（首次，约 10-25 分钟，含模型下载）
.venv\Scripts\python.exe -X utf8 -m knowledge_engine build

:: 命令行体验
.venv\Scripts\python.exe -X utf8 -m knowledge_engine search "数据备份的 3-2-1 方案"
.venv\Scripts\python.exe -X utf8 -m knowledge_engine ask "RAG 的五步流程是什么"

:: 起服务
.venv\Scripts\python.exe -X utf8 -m knowledge_engine serve
```

之后每天用 `update` 增量更新（只重嵌内容有变化的文档，无变化时秒级完成）。

## 功能

**检索侧**
- 混合检索：BM25（jieba 搜索引擎分词）∥ 向量（bge-small-zh-v1.5）→ RRF 融合 → **信噪比加权**（路径惩罚/来源权重）→ 可选 bge-reranker-base 精排
- `ke explain`：检索可解释性诊断——分词、两路原始分、权重、融合全过程
- 检索透明化：每条结果带 `channels`、`channel_scores`（每路原始分）与 `weight`（信噪比权重）
- `/admin/*` 令牌防护（`KE_ADMIN_TOKEN`，绑定 0.0.0.0 时必设）
- 过滤：按来源（四库）/ 按一级分类；向量路可配相似度门槛防弱相似噪声
- 查询 LRU 缓存（索引重建自动失效）+ 查询日志 + `/stats/trending` 热点问题

**问答侧**
- `/ask`：LLM 引用回答（只准依据资料、标注 [n]、找不到就说找不到）
- `session_id` 多轮对话：历史进入 prompt；追问（"它怎么治疗？"）先经 LLM 指代消解改写成独立检索问题再检索，改写失败自动降级单轮
- 句级证据压缩（借鉴 LangChain contextual compression）：长 parent 窗口按查询词相关性抽句再喂 LLM，省 token 降噪声
- `/ask/stream`：SSE 流式问答（evidence → delta* → done 事件）
- 未配置 LLM 时诚实退化为「仅检索」证据模式，不编造

**工程侧**
- 增量索引（content_hash diff）+ 向量对账自愈 + 损坏 HNSW 自动重建
- 内置搜索页 `/ui`（单文件 HTML，零构建依赖，可直接演示）
- Docker（三卷分离 + healthcheck）、每周计划任务、VitePress 组件接入
- `ke backup / restore`：索引库一键打包/恢复（构建锁保证一致性快照、防路径穿越、restore 后双库校验）
- `ke explain`：检索可解释性诊断
- pytest 38 用例（分块 / 检索行为 / 信噪比对抗 / qa 压缩与改写 / API / 备份恢复 roundtrip 全覆盖，
  LLM 路径走 MockTransport 离线测试，备份测试完全隔离于临时目录）

## API

| 端点 | 说明 |
|---|---|
| `GET /` → `/ui` | 内置搜索页（结果高亮、来源徽标、引用跳转、热点问题） |
| `GET /health` | 存活探针 |
| `GET /stats` | 四库文档/块数、模型、缓存命中率、上次构建摘要 |
| `GET /stats/trending` | 近 N 天热点问题 |
| `GET /related?doc_id=` | 相关笔记推荐（文档级向量近邻） |
| `POST /search` | `{query, k, source?, category?, mode?}` mode=hybrid/bm25/vector，结果带 parent 窗口 |
| `GET /search?q=` | 同上，GET 便于浏览器直接调 |
| `POST /ask` | 引用回答；`session_id` 支持多轮追问（自动指代消解）；未配 LLM 时返回「仅检索」证据模式 |
| `POST /ask/stream` | SSE 流式问答 |
| `POST /admin/reload` | 索引重建后热加载 BM25 + 清缓存 |
| `POST /admin/rebuild` | 触发全量/增量构建 |

启动后打开 `http://127.0.0.1:8787/ui` 体验搜索页，`/docs` 有交互式 Swagger。

## 已知局限与治理（诚实版）

1. **信噪比是第一性问题**：78k 块中 94% 来自 Obsidian，其中大量是 AI 聊天转写——
   实测"幽门螺杆菌怎么办"时转写曾压过真正的知识文档。治理：`KE_PATH_PENALTIES` 路径惩罚
   （默认 `**/02-转换后/**` ×0.6）与 `KE_SOURCE_WEIGHTS` 来源权重在融合后加权；
   评测报告的「噪声top5」列持续监控。修复后该查询 top-4 全部命中知识文档 d407。
2. **评测集仅 28 题**：趋势可信、数值有噪声；`scripts/gen_questions.py` 支持 LLM 扩容。
3. **重排默认关闭**：bge-reranker-base 在本语料上实测负优化（见评测表），开关保留待更强模型。
4. **语义缓存默认关闭**：0.97 阈值保守防误命中，`KE_SEMANTIC_CACHE=true` 开启。

## 设计借鉴（站在开源肩膀上）

调研 RAGFlow / QAnything / kotaemon / LlamaIndex / GPTCache / khoj 等项目后，
把五个经过验证的亮点以"本地 CPU + 离线可用"的方式融入（详见 docs/architecture.md §设计借鉴）：

| 借鉴来源 | 融入点 | 本项目实现 |
|---|---|---|
| LlamaIndex parent-document / small-to-big | 检索匹配小块、上下文用大窗口 | 命中块向两侧扩展相邻块作 `parent`，/ask 证据与 /ui 原文抽屉都用它；**服务层实现，索引零重建** |
| kotaemon / RAGFlow 引用可视化 | 点开看原文 | /ui 结果卡"引用抽屉"，原文窗口内 query 词高亮 |
| khoj / Obsidian Smart Connections | 相关笔记推荐 | `GET /related?doc_id=` —— 取文档最长块做向量种子，近邻按文档去重 |
| GPTCache 语义缓存 | 相似问题命中缓存 | 精确缓存未命中时查 query 向量近邻，阈值 0.97 可配（`KE_SEMANTIC_CACHE=true` 开启） |
| AutoRAG / RAGAS 质量门思想 | 检索质量回归门禁 | `ke eval --gate`：最优 MRR@10 回退超 10% 即退出码 1，可挂每周流水线 |

## 检索评测

`eval/golden_set.json`：28 题人工标注（doubao 按 doc_id，其余按路径/标题解析），
覆盖关键词精确、语义改写、口语化三种问法。四策略对比（真实索引、单相关文档、文档级判定，
含信噪比治理后的噪声诊断列）。**注意：28 题全程参与了三轮调参，是 dev 集轨迹而非独立
测试集的泛化结论**；单相关文档下 Recall@5 等价于 Hit@5，按更准确命名报告：

| 检索策略 | Hit@5 | MRR@10 | nDCG@5 | P50 延迟 | P95 延迟 |
|---|---|---|---|---|---|
| BM25 关键词 | 0.857 | 0.695 | 0.733 | 242 ms | 357 ms |
| 向量检索 | 0.750 | 0.738 | 0.737 | 42 ms | 55 ms |
| **混合 RRF + 标题通道（默认）** | **0.964** | **0.790** | **0.834** | 296 ms | 402 ms |
| 混合 + 交叉编码器重排 | 0.929 | 0.777 | 0.811 | 1718 ms | 1991 ms |

**同一 dev 集的三轮迭代轨迹**（每轮都有对抗性测试先行，数值会向调参偏置，泛化待 held-out 集）：

| 版本 | 最优 Hit@5 | 最优 MRR@10 |
|---|---|---|
| 初始（无治理） | 0.321 | 0.283 |
| +路径惩罚 | 0.429 | 0.309 |
| +语域打分 +MMR | 0.464 | 0.335 |
| +标题上下文头 v2 +归因修复 | 0.929（dev）/ 0.833（held-out） | 0.689 / 0.647 |
| **+标题精确匹配通道（当前）** | **0.964 / 0.833** | **0.790 / 0.688** |

未命中归因驱动的修复（标题头/语域扩展/分词去污染）在 held-out 上同步兑现（0.5→0.833），
说明收益来自机制而非 dev 过拟合。当前剩余未命中 1/28（薄内容边界题），归因见 `eval/miss_analysis.md`。

**结论**（dev 集轨迹，泛化结论待 held-out 集）：①信噪比三层治理（路径先验→语域打分→MMR 多样性）累计带来最优召回 +45%、
MRR +18%，全部是配置与算法层改动，索引零重建；②交叉编码器重排确认是噪声放大器
（转写的关键词密度在逐对打分中同样占便宜），保持默认关闭。
噪声列（top-5 中 weight<1 的占比）是**降权覆盖率**诊断而非错误率——语域打分铺开后
更多带轻微对话特征的文章也会被标记，质量真值以 Recall/MRR/nDCG 为准。

复现：`.venv\Scripts\python.exe -X utf8 -m knowledge_engine eval`（`--gate` 挂质量门禁，门禁只看默认策略）。
独立验证：`eval/golden_set_heldout.json`（18 题 held-out 初稿，**待人工复核**，基线独立存储）。首轮基线：混合 MRR@10=0.444（优于 BM25 0.394 / 向量 0.352）；重排再次垫底（0.237、噪声 0.856，第三次独立证实其为噪声放大器）；
`ke eval --golden eval/golden_set_heldout.json` 跑 held-out。未命中归因：
`python -m knowledge_engine.eval_misses` → `eval/miss_analysis.md`。
鲁棒性：`python -m knowledge_engine.eval_robustness` → 错别字 Hit@5 0.750、拒答阈值不可行的实测证据（`eval/robustness.md`）。

## 接入 VitePress 知识站

- **实时模式**：`integration/vitepress/KnowledgeSearch.vue` 全局组件，
  防抖调 /search，渲染命中片段 + 来源徽标 + 跳转链接，接入三步见
  [integration/vitepress/README.md](integration/vitepress/README.md)
- **静态兜底**：`ke export-json` 导出 `public/knowledge-index.json`（全库目录 + 摘录），
  周更新自动同步进 VitePress `public/`，可配 fuse.js 离线轻检索

## 每周自动更新

```powershell
schtasks /Create /TN "KnowledgeEngine-WeeklyUpdate" /SC WEEKLY /D SUN /ST 22:00 `
  /TR "powershell -ExecutionPolicy Bypass -File <repo-root>\scripts\weekly_update.ps1" /F
```

链路：增量构建 → 静态导出 → `/admin/reload` 热加载 → 同步 VitePress。详见 [docs/pipeline.md](docs/pipeline.md)。

## Docker

```bash
docker compose run --rm build   # 容器内构建索引（模型缓存独立卷，不重复下载）
docker compose up -d            # 起服务 :8787
```

数据源四卷只读挂载，索引落 `./store`，升级镜像不丢索引。

## 环境踩坑（Windows 原生扩展兼容性）

本机实测出四类问题，全部解决并记录在 [docs/architecture.md](docs/architecture.md)：

1. **py3.12 下 chromadb（hnswlib/rust 双后端）与 onnxruntime 1.22+ 全部段错误**
   → faulthandler 逐层定位，锁死 `py3.11 + chromadb 0.5.23 + ort 1.20.1` 组合；
2. **chromadb 导入即连 posthog 遥测，境内网络挂死** → import 前强制 `ANONYMIZED_TELEMETRY=False`；
3. **中文路径下 Git Bash 命令静默哑火 + editable .pth 被丢弃** → 文件操作走 Python、包用常规安装；
4. **pip 安装副本的项目根推算错误**（`parents[2]` 在 site-packages 下层级不同，
   索引被写进 `.venv/Lib/store`）→ 改为向上遍历找 pyproject.toml。
   这些坑直接催生了索引器的「向量对账自愈」机制（见 architecture.md §7）。

## 目录

```
src/knowledge_engine/   # 全部核心代码（~2900 行，18 个模块）
  loaders.py chunker.py store.py bm25.py vector.py
  retriever.py qa.py indexer.py engine.py server.py cli.py eval_runner.py exporter.py
tests/                  # 分块 / 混合检索 / API 三层用例
eval/                   # golden set + 评测报告
scripts/                # 每周更新 ps1/bat
integration/vitepress/  # 搜索组件 + 接入文档
docs/                   # 架构设计 / 流水线
```

## 隐私边界

索引与检索全部本地（SQLite + Chroma 文件库），不出网（模型本地 ONNX 推理）。
仅当配置 `KE_QA_MODEL` 指向云端 LLM 时，`/ask` 的**检索片段**才会发往该服务；
简历等个人材料默认只在本机索引，勿将 `store/` 随仓库公开。
