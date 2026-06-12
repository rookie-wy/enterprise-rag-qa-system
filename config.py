# config.py
from dataclasses import dataclass

@dataclass
class RAGConfig:
    # 文档处理
    chunk_size: int = 512
    chunk_overlap: int = 64

    # 检索
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    hybrid_top_k: int = 50
    rerank_top_k: int = 5
    rrf_k: int = 60

    # 生成
    max_new_tokens: int = 512
    temperature: float = 0.1
    repetition_penalty: float = 1.05

    # 查询改写
    enable_query_rewrite: bool = True
    rewrite_num_variants: int = 3

    # 模型路径
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    llm_model: str = "Qwen/Qwen2-1.5B-Instruct"

    # 硬件
    device: str = "cpu"

    # 路径
    data_dir: str = "./data"
    index_dir: str = "./index"
    manifest_path: str = "file_manifest.json"
    chunks_cache_path: str = "chunks_cache.pkl"

    # 缓存 (Redis)
    enable_redis_cache: bool = True
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 3600
    max_mem_cache_items: int = 1000

    # Chroma 向量数据库
    chroma_persist_dir: str = "./index/chroma"
    chroma_collection_name: str = "documents"
    enable_qa_pair_chunking: bool = True  # 是否将 question+answer 也作为切片

    # PostgreSQL (持久化)
    postgres_url: str = "postgresql+asyncpg://rag_user:123456@localhost:5432/rag_db"
    postgres_pool_size: int = 10

    # 多轮对话记忆
    session_ttl_seconds: int = 1800   # Redis中会话缓存TTL

    # 断路器
    llm_circuit_failure_threshold: int = 3
    llm_circuit_recovery_timeout: int = 60
    rerank_circuit_failure_threshold: int = 5
    rerank_circuit_recovery_timeout: int = 30

    # 重试
    max_retries: int = 3
    retry_min_wait: float = 0.5
    retry_max_wait: float = 10.0