# 每周自动更新流水线

知识引擎的更新与既有周构建流水线（科技雷达 / 手机站 / VitePress）同节奏：
**数据源变了 → 增量索引 → 导出前端静态索引 → 热加载服务**，全程不重启。

## 更新链路

```
每周触发（schtasks 或手动）
   │
   ├─ 1. ke update         增量构建：只重新分块/嵌入「内容哈希变化」的文档，
   │                       消失文档双库（SQLite+Chroma）清除，BM25 秒级重建
   ├─ 2. ke export-json    导出 public/knowledge-index.json（前端静态索引）
   ├─ 3. POST /admin/reload  服务在跑则热加载 BM25（向量库 Chroma 本身持久化，无需重载）
   └─ 4. 同步 knowledge-index.json → VitePress public/
```

增量构建的幂等性：没有任何文档变化时，`update` 输出
`docs_changed: 0, docs_deleted: 0, chunks_written: 0`，只花一次全库哈希的时间。

## Windows 任务计划程序（本机方案）

```powershell
schtasks /Create /TN "KnowledgeEngine-WeeklyUpdate" `
  /SC WEEKLY /D SUN /ST 22:00 `
  /TR "powershell -ExecutionPolicy Bypass -File D:\02-项目\knowledge-engine\scripts\weekly_update.ps1" `
  /F
```

- 日志：`logs/update_YYYY-MM-DD.log`（PowerShell `Tee-Object` 双写控制台与文件）
- 手动触发：直接双击 `scripts\一键更新.bat`
- 查看/删除：`schtasks /Query /TN KnowledgeEngine-WeeklyUpdate` / `schtasks /Delete ...`

## GitHub Actions（若周构建在 CI 侧）

若以后把周构建搬上 Actions，加一个 job 即可（runner 需能访问数据源，
或把四库同步为私有仓库缓存）：

```yaml
jobs:
  knowledge-engine:
    runs-on: [self-hosted, windows]   # 数据源在本地，用自托管 runner
    steps:
      - uses: actions/checkout@v4
      - name: 增量更新索引
        working-directory: D:\02-项目\knowledge-engine
        run: .venv\Scripts\python.exe -X utf8 -m knowledge_engine update
      - name: 服务热加载
        run: |
          try { Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8787/admin/reload" -TimeoutSec 5 } catch { }
```

## Docker 场景

```bash
docker compose run --rm build          # 容器内全量/增量构建
docker compose up -d                   # 起服务
curl -X POST localhost:8787/admin/rebuild   # 或直接 API 触发重建
```

索引落在 `./store` 卷，服务升级镜像不丢索引；
embedding 模型缓存在 `hf-cache` 卷，不重复下载。

## 排错速查

| 症状 | 处置 |
|---|---|
| `update` 报 doc_id 冲突 | 检查是否有两个来源路径哈希撞车（load_all 会显式抛错） |
| 检索结果没变化 | 确认调用过 `/admin/reload`，或重启 serve |
| 首次构建卡在模型下载 | 确认 `HF_ENDPOINT=https://hf-mirror.com`（国内网络） |
| ChromaDB 段错误 | 见 docs/architecture.md 踩坑实录：锁 py3.11 + chromadb 0.5.23 |
