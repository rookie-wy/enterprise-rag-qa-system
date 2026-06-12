# retriever.py
import numpy as np
import time
from sentence_transformers import CrossEncoder
from typing import List, Tuple, Dict
from monitoring import RETRIEVAL_LATENCY, RERANK_LATENCY
from chroma_store import ChromaStore


class HybridRetriever:
    def __init__(self, config, indexer, chroma_store: ChromaStore = None):
        self.config = config
        self.indexer = indexer
        self.chroma_store = chroma_store or ChromaStore(config)
        self.reranker = CrossEncoder(config.reranker_model, max_length=512)

    def hybrid_search(self, query: str, top_k: int = None) -> Tuple[List[dict], List[float]]:
        start = time.time()
        if top_k is None:
            top_k = self.config.hybrid_top_k

        # 1. Chroma向量检索
        vector_chunks, vector_scores = self.chroma_store.search(query, top_k)
        # 构造向量结果的rank映射（基于索引位置）
        vector_rank = {i: rank + 1 for rank, (_, _) in enumerate(zip(vector_chunks, vector_scores))}

        # 2. BM25检索（需要将chunk文本转成列表）
        bm25_indices, bm25_scores = self.indexer.retrieve_bm25(query, top_k)
        bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_indices)}

        # 3. RRF融合
        # 注意：vector_chunks的索引是动态的，需要用chunk的hash作为统一标识
        # 为了简化，我们构建一个从hash到chunk的映射，以及hash到BM25索引位置的映射
        all_chunks_dict = {}  # hash -> chunk
        rrf_scores = {}  # hash -> score

        # 处理向量结果
        for rank, chunk in enumerate(vector_chunks):
            h = chunk['hash']
            all_chunks_dict[h] = chunk
            rrf_scores[h] = 1 / (self.config.rrf_k + rank + 1)

        # 处理BM25结果
        for rank, idx in enumerate(bm25_indices):
            chunk = self.indexer.chunks[idx]
            h = chunk['hash']
            if h not in all_chunks_dict:
                all_chunks_dict[h] = chunk
                rrf_scores[h] = 0.0
            rrf_scores[h] += 1 / (self.config.rrf_k + rank + 1)

        # 排序
        sorted_hashes = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
        top_chunks = [all_chunks_dict[h] for h in sorted_hashes[:top_k]]
        top_scores = [rrf_scores[h] for h in sorted_hashes[:top_k]]

        RETRIEVAL_LATENCY.observe(time.time() - start)
        return top_chunks, top_scores

    def rerank(self, query: str, chunks: List[dict], top_k: int = None) -> List[dict]:
        start = time.time()
        if top_k is None:
            top_k = self.config.rerank_top_k
        if not chunks:
            return []
        pairs = [[query, chunk['text']] for chunk in chunks]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        result = [chunk for chunk, _ in ranked[:top_k]]
        RERANK_LATENCY.observe(time.time() - start)
        return result