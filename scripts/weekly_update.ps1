# 每周增量更新知识引擎 —— 任务计划程序 / 手动均可调用
# 注册计划任务（每周日 22:00）：
#   schtasks /Create /TN "KnowledgeEngine-WeeklyUpdate" /SC WEEKLY /D SUN /ST 22:00 ^
#     /TR "powershell -ExecutionPolicy Bypass -File <repo-root>\scripts\weekly_update.ps1" /F
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir ("update_" + (Get-Date -Format "yyyy-MM-dd") + ".log")

Set-Location $Root
$env:HF_ENDPOINT = "https://hf-mirror.com"

"===== 知识引擎每周更新 $(Get-Date) =====" | Tee-Object -FilePath $Log -Append

# 1) 增量更新索引（只重嵌变更/新增文档）
& .venv\Scripts\python.exe -X utf8 -m knowledge_engine update 2>&1 | Tee-Object -FilePath $Log -Append
if ($LASTEXITCODE -ne 0) { throw "增量更新失败，退出码 $LASTEXITCODE" }

# 2) 导出前端静态索引（供 VitePress 离线搜索兜底）
& .venv\Scripts\python.exe -X utf8 -m knowledge_engine export-json 2>&1 | Tee-Object -FilePath $Log -Append

# 3) 服务若在运行，热加载 BM25 索引（无需重启）
try {
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8787/admin/reload" -TimeoutSec 5 | Out-Null
    "已通知 8787 服务热加载索引" | Tee-Object -FilePath $Log -Append
} catch {
    "服务未运行，跳过热加载" | Tee-Object -FilePath $Log -Append
}

# 4) 把静态索引导入 VitePress 工程 public/（通过环境变量 KE_VITEPRESS_PUBLIC 按需启用）
$VitePressPublic = $env:KE_VITEPRESS_PUBLIC
if ($VitePressPublic -and (Test-Path $VitePressPublic)) {
    Copy-Item (Join-Path $Root "public\knowledge-index.json") $VitePressPublic -Force
    "静态索引已同步到 VitePress public/" | Tee-Object -FilePath $Log -Append
}

"===== 更新完成 $(Get-Date) =====" | Tee-Object -FilePath $Log -Append
