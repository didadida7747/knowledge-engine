"""全局配置：全部可通过环境变量（KE_ 前缀）或 .env 覆盖。"""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# 默认走 HF 镜像，国内网络可用；如需官方源在 .env 里覆盖为 https://huggingface.co
os_hf = "https://hf-mirror.com"

def _find_project_root() -> Path:
    """从本文件向上找 pyproject.toml。

    不能写死 parents[N]：源码树里是 src/knowledge_engine/config.py，
    而安装副本在 .venv/Lib/site-packages/knowledge_engine/config.py，
    层级不同——曾因此把整个索引写进 .venv/Lib/store。
    """
    for p in Path(__file__).resolve().parents:
        if (p / "pyproject.toml").exists():
            return p
    return Path.cwd()


_PROJECT_ROOT = _find_project_root()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_prefix="KE_",
        extra="ignore",
    )

    # ---- 数据源 ----
    # 启用哪些来源：doubao / obsidian / resources / internship（测试可置空）
    enabled_sources: list[str] = ["doubao", "obsidian", "resources", "internship"]
    doubao_content_json: Path = Path(r"E:\02-项目\ai资料(豆包)\_手机网站构建\content.json")
    doubao_root: Path = Path(r"E:\02-项目\ai资料(豆包)")
    # 手机站 base URL，用于生成 #/doc/<id> 引用跳转
    doubao_site_url: str = "http://127.0.0.1:8080/资料库手机版.html"
    obsidian_vault: Path | None = Path(r"D:\A-github and obsidian\new")
    extra_folders: list[Path] = [
        Path(r"E:\01-资料\个人资源库"),
        Path(r"E:\01-资料\找实习"),
    ]
    # 不入库的目录/文件（glob，相对各源根目录匹配）
    exclude_globs: list[str] = [
        "**/.obsidian/**",
        "**/.spec-workflow/**",
        "**/.git/**",
        "**/node_modules/**",
        "**/.trash/**",
        "**/~$*",
    ]

    # ---- 分块 ----
    chunk_size: int = 600          # 单块字符数（中文）
    chunk_overlap: int = 120       # 相邻块重叠
    min_chunk_chars: int = 60      # 短于此并入前一块
    max_chunks_per_doc: int = 500

    # ---- 检索 ----
    retrieve_top_k: int = 30       # 每路召回条数（融合前）
    final_top_k: int = 8           # 最终返回条数
    rrf_k: int = 60                # RRF 平滑常数
    vector_min_sim: float = 0.0    # 向量路相似度门槛（0=关；bge 系实测 0.3 以上才相关）
    # small-to-big（借鉴 LlamaIndex parent-document）：检索匹配小块，
    # 命中后扩展相邻块作 parent 窗口供问答/原文预览；0=关
    parent_radius: int = 1
    parent_max_chars: int = 2400
    # 语义缓存（借鉴 GPTCache）：query 向量相似超过阈值直接返回缓存结果；
    # 保守默认关，阈值按 bge 系实测 0.97 以上才基本同义
    semantic_cache: bool = False
    semantic_threshold: float = 0.97
    enable_rerank: bool = False    # 交叉编码器重排：默认关！实测在本语料上
    # 拉低 MRR（0.283→0.254）且 P50 延迟 509ms→6.2s（见 eval/report.md），
    # 保留为可选开关，供更强模型/更小候选池时启用。
    # v2 块（标题头）上重排质量转正（dev MRR 0.779），但 24 候选×512 token 太慢；
    # 以下两项控制重排成本：候选数与每对最大 token 长度
    rerank_model: str = "Xenova/bge-reranker-base"  # ONNX 版（huggingface_hub 拉取）
    rerank_top_n: int = 10         # 只精排融合后前 N 条（原 24 条是延迟元凶）
    rerank_max_length: int = 384   # 交叉编码器输入截断（512→384，标题头在前已含关键信息）

    # ---- 信噪比治理（三层）----
    # 现实：78k 块中 94% 来自 Obsidian，其中大量是 AI 聊天转写，会淹没策划过的知识文档。
    # L1 来源权重（未列出的=1.0）与 L2 路径惩罚（首个命中 glob 生效）是廉价先验；
    # L3 语域打分（quality.register_score）从文本特征识别转录，泛化到任何新目录。
    source_weights: dict[str, float] = {}
    path_penalties: list[list] = [
        ["**/02-转换后/**", 0.6],   # 聊天转写目录（AI 过程记录，非策划知识）
    ]
    enable_register: bool = True   # L3 语域打分开关
    register_alpha: float = 0.7    # 语域降权强度：weight ×= 1 - alpha × register_score
    # 标题亲和度（BM25F-lite 字段加权）：查询词对文档标题覆盖率 ≥ title_cover 时
    # weight ×= title_boost。救"产出文档的调研会话转录 tf 碾压文档本身"的场景
    title_boost: float = 1.5
    title_cover: float = 0.8
    # MMR 多样性重排（Carbonell & Goldstein 1998）：λ=1 关闭；
    # 同时抑制"转写挤占"与"top-N 全是同一篇的相邻块"
    mmr_lambda: float = 0.7
    # /admin/* 管理端点令牌：留空=仅本机可用；非回环绑定必须设置（启动时强制校验）
    admin_token: str = ""
    # 读接口令牌（/search /ask /related /stats）：索引含私人笔记时建议设置；
    # 留空=不启用（仅回环绑定场景）
    read_token: str = ""
    # CORS 白名单：明确的前端来源，绝不使用 *
    cors_origins: list[str] = [
        "http://localhost:8787", "http://127.0.0.1:8787",
        "http://localhost:8080", "http://127.0.0.1:8080",
        "http://localhost:5173", "http://127.0.0.1:5173",
    ]

    # ---- Embedding ----
    embedding_provider: str = "fastembed"   # fastembed | openai | dummy
    embed_model: str = "BAAI/bge-small-zh-v1.5"
    embed_batch_size: int = 64
    openai_base_url: str = ""               # OpenAI 兼容接口（如 SiliconFlow/本地 vLLM）
    openai_api_key: str = ""
    openai_embed_model: str = "BAAI/bge-small-zh-v1.5"

    # ---- 问答 ----
    qa_model: str = ""                      # 留空则 /ask 走「仅检索」模式
    qa_max_context_chars: int = 6000
    qa_temperature: float = 0.2
    qa_sentence_compress: bool = True       # 句级证据压缩：长 parent 窗口按查询词相关性抽句

    # ---- 服务 ----
    host: str = "127.0.0.1"
    port: int = 8787

    # ---- 存储 ----
    store_dir: Path = _PROJECT_ROOT / "store"

    @property
    def chroma_dir(self) -> Path:
        return self.store_dir / "chroma"

    @property
    def db_path(self) -> Path:
        return self.store_dir / "engine.sqlite3"


def load_settings() -> Settings:
    import os

    os.environ.setdefault("HF_ENDPOINT", os_hf)
    s = Settings()
    s.store_dir.mkdir(parents=True, exist_ok=True)
    return s
