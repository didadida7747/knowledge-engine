FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_ENDPOINT=https://hf-mirror.com \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

# 系统依赖：onnxruntime 运行需要 libgomp
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .

# /data  挂载四库数据源（只读）
# /store 挂载索引持久化（SQLite + ChromaDB）
# /hf    挂载 HF 模型缓存，避免每次构建重新下载
VOLUME ["/store", "/hf"]
ENV KE_STORE_DIR=/store \
    HF_HOME=/hf

EXPOSE 8787
CMD ["uvicorn", "knowledge_engine.server:app", "--host", "0.0.0.0", "--port", "8787"]
