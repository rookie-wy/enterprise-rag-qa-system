# rag_engine.py
import asyncio
import time
from typing import AsyncGenerator, Optional, List, Dict
from tenacity import retry, stop_after_attempt, wait_exponential
from config import RAGConfig
from document_processor import DocumentProcessor
from indexer import Indexer
from query_rewriter import QueryRewriter
from retriever import HybridRetriever
from generator import Generator
from cache_manager import CacheManager
from circuit_breaker import AsyncCircuitBreaker
from monitoring import record_cache_hit, record_degradation, record_model_error
from chroma_store import ChromaStore
from memory_manager import MemoryManager
from ab_testing import ABTestManager
import redis.asyncio as redis
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker


class RAGEngine:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.processor = DocumentProcessor(config)
        self.indexer = Indexer(config)
        self.cache = CacheManager(config)
        self.rewriter = QueryRewriter(config) if config.enable_query_rewrite else None
        self.generator = Generator(config)

        # 新增：Chroma存储
        self.chroma_store = ChromaStore(config)

        # 新增：PostgreSQL和Redis
        self.async_engine = create_async_engine(config.postgres_url, pool_size=config.postgres_pool_size)
        self.db_session_factory = async_sessionmaker(self.async_engine, expire_on_commit=False)
        self.redis_client = redis.Redis.from_url(config.redis_url, decode_responses=False)

        # 新增：记忆管理器
        self.memory_manager = MemoryManager(config, self.db_session_factory, self.redis_client)

        # 新增：A/B测试管理器
        self.ab_testing = ABTestManager(config, self.db_session_factory)

        self.retriever = None

        # 断路器
        self.llm_breaker = AsyncCircuitBreaker(
            failure_threshold=config.llm_circuit_failure_threshold,
            recovery_timeout=config.llm_circuit_recovery_timeout
        )
        self.rerank_breaker = AsyncCircuitBreaker(
            failure_threshold=config.rerank_circuit_failure_threshold,
            recovery_timeout=config.rerank_circuit_recovery_timeout
        )

    def build_index(self, incremental=True):
        if incremental:
            chunks = self.processor.build_chunks_incremental()
        else:
            chunks = self.processor.build_chunks_full()
        self.indexer.build(chunks)
        self.indexer.save()
        # 同时写入Chroma
        self.chroma_store.rebuild_from_chunks(chunks)
        self.retriever = HybridRetriever(self.config, self.indexer, self.chroma_store)

    def load_index(self):
        self.indexer.load()
        # 如果Chroma目录存在则加载，否则从indexer同步重建
        import os
        if os.path.exists(self.config.chroma_persist_dir) and len(os.listdir(self.config.chroma_persist_dir)) > 0:
            # Chroma会自动加载持久化数据
            pass
        else:
            self.chroma_store.rebuild_from_chunks(self.indexer.chunks)
        self.retriever = HybridRetriever(self.config, self.indexer, self.chroma_store)

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=0.5, min=0.5, max=5))
    async def _safe_rewrite(self, query: str):
        return self.rewriter.rewrite(query)

    async def ask_stream_with_memory(self, session_id: str, query: str, user_id: Optional[str] = None):
        # 1. 获取A/B实验配置
        variant, ab_config = await self.ab_testing.get_variant(user_id or "anonymous", "rag_retrieval_strategy")
        hybrid_top_k = ab_config.get('hybrid_top_k',
                                     self.config.hybrid_top_k) if variant == 'B' else self.config.hybrid_top_k
        rerank_top_k = ab_config.get('rerank_top_k',
                                     self.config.rerank_top_k) if variant == 'B' else self.config.rerank_top_k
        use_rewrite = ab_config.get('enable_query_rewrite',
                                    self.config.enable_query_rewrite) if variant == 'B' else self.config.enable_query_rewrite

        # 2. 获取对话历史
        history = await self.memory_manager.get_conversation_history(session_id, limit=10)

        # 3. 获取长期记忆
        memories = await self.memory_manager.get_relevant_memories(user_id, query)

        # 4. 构建增强查询
        enhanced_query = self._build_contextual_query(query, history, memories)

        # 5. 保存用户消息
        await self.memory_manager.add_message(session_id, 'user', query, is_completed=True)
        assistant_msg_id = await self.memory_manager.add_message(session_id, 'assistant', '', is_completed=False)

        # 6. 执行RAG流程
        start_time = time.time()
        full_answer = ""
        async for token in self._ask_stream_enhanced(
                enhanced_query, history, memories, hybrid_top_k, rerank_top_k, use_rewrite
        ):
            full_answer += token
            yield token

        # 7. 更新AI消息
        latency_ms = int((time.time() - start_time) * 1000)
        await self.memory_manager.update_message_completion(assistant_msg_id, full_answer)

        # 8. 记录A/B指标
        await self.ab_testing.record_metric("rag_retrieval_strategy", variant, "latency_ms", latency_ms)
        await self.ab_testing.record_metric("rag_retrieval_strategy", variant, "answer_length", len(full_answer))

    def _build_contextual_query(self, query: str, history: List[Dict], memories: List[Dict]) -> str:
        parts = []
        if memories:
            memory_text = "，".join([m['content'][:100] for m in memories[:3]])
            parts.append(f"用户相关信息：{memory_text}")
        if history:
            recent = history[-3:] if len(history) > 3 else history
            history_text = "。".join([f"{h['role']}:{h['content'][:100]}" for h in recent])
            parts.append(f"对话历史：{history_text}")
        parts.append(f"当前问题：{query}")
        return "\n".join(parts)

    async def _ask_stream_enhanced(self, enhanced_query: str, history: List[Dict], memories: List[Dict],
                                   hybrid_top_k: int, rerank_top_k: int, use_rewrite: bool):
        # 查询改写（若启用）
        queries = [enhanced_query]
        if use_rewrite and self.rewriter:
            try:
                variants = await self._safe_rewrite(enhanced_query)
                queries = list(set([enhanced_query] + variants))
            except Exception:
                pass

        # 检索
        all_chunks = {}
        for q in queries:
            chunks, _ = self.retriever.hybrid_search(q, top_k=hybrid_top_k)
            for ch in chunks:
                all_chunks[ch['hash']] = ch

        candidate_chunks = list(all_chunks.values())

        # 重排序
        try:
            reranked = await self.rerank_breaker.call(
                self.retriever.rerank, enhanced_query, candidate_chunks, rerank_top_k
            )
        except Exception:
            reranked = candidate_chunks[:rerank_top_k]

        # 生成
        try:
            async for token in await self.llm_breaker.call(
                    self.generator.generate_stream, enhanced_query, reranked
            ):
                yield token
        except Exception:
            record_degradation("generation_failed")
            fallback = "系统暂时无法生成答案，以下是相关文档片段：\n" + "\n".join(
                [ch['text'][:200] for ch in reranked[:3]])
            for token in fallback:
                yield token