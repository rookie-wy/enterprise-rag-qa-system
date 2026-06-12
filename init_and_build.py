#!/usr/bin/env python3
# init_and_build.py
"""
一键初始化数据库表并构建RAG索引。
支持幂等运行：已存在的表不会重复创建，已存在的索引会被全量重建。
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import asyncio
from config import RAGConfig
from rag_engine import RAGEngine
from database import init_db  # 同步初始化表结构


def main():
    print("=" * 60)
    print("开始初始化数据库表...")
    config = RAGConfig()

    # 1. 初始化 PostgreSQL 表结构（同步执行，幂等）
    try:
        init_db(config.postgres_url)
        print("✅ 数据库表初始化完成（已存在的表跳过）")
    except Exception as e:
        print(f"❌ 数据库初始化失败: {e}")
        return

    # 2. 构建 RAG 索引（全量重建）
    print("\n开始构建 RAG 索引（全量重建）...")
    engine = RAGEngine(config)
    try:
        engine.build_index(incremental=False)  # 全量重建，忽略已有缓存
        print("✅ RAG 索引构建完成")
    except Exception as e:
        print(f"❌ 索引构建失败: {e}")
        return

    print("\n🎉 所有初始化步骤完成！")
    print("👉 现在可以启动 API 服务： python api.py")


if __name__ == "__main__":
    main()