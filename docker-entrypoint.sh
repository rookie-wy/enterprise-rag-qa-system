#!/bin/bash
set -e

# 等待 PostgreSQL 和 Redis 就绪（可选，Compose 已依赖健康检查）
echo "Checking database connection..."
python -c "import asyncio; from config import RAGConfig; from database import init_db; init_db(RAGConfig().postgres_url); print('Database OK')"

# 检查索引是否存在，若不存在则构建（避免每次启动都重建）
if [ ! -d "/app/index/chroma" ] || [ -z "$(ls -A /app/index/chroma 2>/dev/null)" ]; then
    echo "Index not found, building now..."
    python init_and_build.py
else
    echo "Index already exists, skipping build."
fi

# 启动 API 服务
exec python api.py