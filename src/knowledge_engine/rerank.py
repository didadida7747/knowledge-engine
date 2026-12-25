"""交叉编码器重排：onnxruntime + tokenizers 直跑 ONNX，无 Torch 依赖。

注：fastembed 0.9.x 已不含 TextCrossEncoder，这里直接加载
Xenova 转换的 bge-reranker ONNX（默认量化版 ~280MB，CPU 毫秒级/对）。
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


class OnnxCrossEncoder:
    """query-passage 逐对打分。分数越高越相关（sigmoid 前的 logits）。"""

    def __init__(self, model_name: str = "Xenova/bge-reranker-base",
                 max_length: int = 512, batch_size: int = 16):
        import numpy as np
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self._np = np
        self._batch_size = max(1, int(batch_size))
        repo = model_name
        try:
            onnx_file = "onnx/model_quantized.onnx"
            self.model_path = hf_hub_download(repo_id=repo, filename=onnx_file)
        except Exception as exc:
            log.warning("量化重排模型拉取失败（%s），回退至 fp32 模型: %s", repo, exc)
            onnx_file = "onnx/model.onnx"  # 无量化版时退回 fp32
            self.model_path = hf_hub_download(repo_id=repo, filename=onnx_file)
        log.info("cross-encoder 模型: %s (%s)", repo, onnx_file)

        self.tokenizer = Tokenizer.from_file(
            hf_hub_download(repo_id=repo, filename="tokenizer.json")
        )
        self.tokenizer.enable_truncation(max_length=max(32, int(max_length)))
        self.tokenizer.enable_padding()  # 批内 pad 到最长

        opts = ort.SessionOptions()
        # 限制单次推理占用核数，防止并发请求时 CPU 争抢导致尾延迟飙升
        opts.intra_op_num_threads = min(os.cpu_count() or 4, 4)
        self.session = ort.InferenceSession(
            self.model_path, opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        np = self._np
        out: list[float] = []
        for i in range(0, len(passages), self._batch_size):
            batch = passages[i:i + self._batch_size]
            enc = self.tokenizer.encode_batch([(query, p) for p in batch])
            feed = {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            }
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            logits = self.session.run(None, feed)[0]
            out.extend(float(x) for x in np.asarray(logits).reshape(-1))
        return out
