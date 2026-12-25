"""命令行入口：explain / build / update / search / ask / serve / eval / export-json / backup / restore。"""
from __future__ import annotations

import argparse
import json
import logging
import sys


def main(argv=None):
    import os

    # chromadb 导入即初始化 posthog 遥测，国内网络会挂死——必须先于 import 关掉
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    p = argparse.ArgumentParser(prog="ke", description="四库统一知识引擎")
    sub = p.add_subparsers(dest="cmd", required=True)

    ep = sub.add_parser("explain", help="解释一次检索：分词、两路原始结果、权重与融合")
    ep.add_argument("query")
    ep.add_argument("-k", type=int, default=5)

    b = sub.add_parser("build", help="全量构建索引（--full 强制清空重建）")
    b.add_argument("--full", action="store_true")

    sub.add_parser("update", help="增量更新（每周流水线用）")

    q = sub.add_parser("search", help="检索")
    q.add_argument("query")
    q.add_argument("-k", type=int, default=8)
    q.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    q.add_argument("--source", choices=["doubao", "obsidian", "resources", "internship"])
    q.add_argument("--category", help="按一级分类过滤，如「前沿科技雷达」")

    a = sub.add_parser("ask", help="问答（引用回答或仅检索）")
    a.add_argument("question")
    a.add_argument("-k", type=int, default=8)
    a.add_argument("--source", choices=["doubao", "obsidian", "resources", "internship"])
    a.add_argument("--category")

    sv = sub.add_parser("serve", help="启动 FastAPI")
    sv.add_argument("--host", default=None)
    sv.add_argument("--port", type=int, default=None)

    ev = sub.add_parser("eval", help="跑检索评测，输出 eval/report.md")
    ev.add_argument("--golden", default=None)
    ev.add_argument("--out", default=None)
    ev.add_argument("--gate", action="store_true",
                    help="质量门禁：最优 MRR@10 回退超 10%% 时退出码 1（可挂 CI/流水线）")

    ex = sub.add_parser("export-json", help="导出轻量文档索引 JSON（供前端离线搜索）")
    ex.add_argument("--out", default=None)
    ex.add_argument("--excerpt", type=int, default=300)

    bk = sub.add_parser("backup", help="备份索引库（SQLite+Chroma）为 zip")
    bk.add_argument("--out", default=None)
    rs = sub.add_parser("restore", help="从 zip 恢复索引库")
    rs.add_argument("zip_path")

    args = p.parse_args(argv)

    if args.cmd == "explain":
        from .bm25 import tokenize
        from .engine import Engine
        from .retriever import format_hits_console

        with Engine(with_reranker=False) as e:
            q_str = args.query
            print(f"query: {q_str}")
            print(f"tokens: {tokenize(q_str)}\n")

            bm = e.retriever.bm25.search(q_str, 8)
            rows = e.store.chunk_by_ids([cid for cid, _ in bm])
            print("── BM25 路（原始分 × 权重）──")
            for cid, score in bm:
                r = rows.get(cid)
                if not r:
                    continue
                w = e.retriever.weight_for(r.source, r.path)
                print(f"  {score:8.3f} ×{w:<5.2f} {r.doc_title[:40]} [{r.source}]")

            vec = e.chroma.query(e.embedder.embed_query(q_str), 8)
            rows = e.store.chunk_by_ids([cid for cid, _ in vec])
            print("── 向量路（cosine 相似 × 权重）──")
            for cid, sim in vec:
                r = rows.get(cid)
                if not r:
                    continue
                w = e.retriever.weight_for(r.source, r.path)
                print(f"  {sim:8.3f} ×{w:<5.2f} {r.doc_title[:40]} [{r.source}]")

            print(f"── 融合结果（hybrid, top {args.k}）──")
            print(format_hits_console(e.search(q_str, k=args.k, mode="hybrid")) or "（无结果）")
        return 0

    if args.cmd in ("build", "update"):
        from .engine import Engine

        with Engine(with_reranker=False) as e:
            summary = e.build(full=(args.cmd == "build" and args.full))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "search":
        from .engine import Engine
        from .retriever import format_hits_console

        with Engine() as e:
            hits = e.search(args.query, k=args.k, source=args.source,
                            category=args.category, mode=args.mode)
        print(format_hits_console(hits) or "（无结果）")
        return 0

    if args.cmd == "ask":
        from .engine import Engine

        with Engine() as e:
            result = e.ask(args.question, k=args.k, source=args.source,
                           category=args.category)
        if result.get("mode") == "retrieval-only":
            print("⚠ 未配置 QA 模型（KE_QA_MODEL），以下为检索证据：\n")
            for ev in result["evidence"]:
                print(f"[{ev['n']}] ({ev['score']:.3f}) {ev['title']}")
                print(f"    {ev['snippet']}")
                print(f"    ↳ {ev['url'] or ev['path']}")
        else:
            print(result["answer"])
            print("\n—— 引用 ——")
            for c in result.get("citations", []):
                print(f"[{c['n']}] {c['title']}  ↳ {c['url'] or c['path']}")
        return 0

    if args.cmd == "serve":
        import uvicorn

        from .config import load_settings
        from .engine import Engine
        from .server import create_app, validate_bind_security

        s = load_settings()
        bind_host = args.host or s.host
        bind_port = args.port or s.port
        validate_bind_security(bind_host, s)
        with Engine() as e:
            app = create_app(e)
            print(f"知识引擎已启动: http://{bind_host}:{bind_port}/ui  （内置搜索页）")
            print(f"API 文档:       http://{bind_host}:{bind_port}/docs")
            uvicorn.run(app, host=bind_host, port=bind_port)
        return 0

    if args.cmd == "eval":
        from .eval_runner import run_eval

        run_eval(golden_path=args.golden, out_path=args.out, gate=args.gate)
        return 0

    if args.cmd == "export-json":
        from .exporter import export_search_json

        out = export_search_json(excerpt=args.excerpt, out_path=args.out)
        print(f"已导出: {out}")
        return 0

    if args.cmd == "backup":
        from .ops import backup

        print(f"备份完成: {backup(args.out)}")
        return 0

    if args.cmd == "restore":
        from .ops import restore

        print(f"恢复完成: {restore(args.zip_path)}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
