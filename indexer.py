# indexer.py
import numpy as np
import faiss
import pickle
import jieba
import os
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from typing import List, Tuple

class Indexer:
    def __init__(self, config):
        self.config = config
        self.embed_model = SentenceTransformer(config.embedding_model)
        self.chunks = None
        self.bm25 = None
        self.faiss_index = None
        self.embeddings = None

    def build(self, chunks: List[dict]):
        self.chunks = chunks
        texts = [c['text'] for c in chunks]

        # BM25
        tokenized_corpus = [list(jieba.cut(text)) for text in texts]
        self.bm25 = BM25Okapi(tokenized_corpus, k1=self.config.bm25_k1, b=self.config.bm25_b)

        # 向量索引
        print("计算向量嵌入...")
        self.embeddings = self.embed_model.encode(
            texts, normalize_embeddings=True, show_progress_bar=True
        )
        dim = self.embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(self.embeddings.astype(np.float32))
        print(f"索引构建完成，共 {len(chunks)} 个切片")

    def save(self):
        os.makedirs(self.config.index_dir, exist_ok=True)
        faiss.write_index(self.faiss_index, os.path.join(self.config.index_dir, "faiss.index"))
        with open(os.path.join(self.config.index_dir, "bm25.pkl"), 'wb') as f:
            pickle.dump(self.bm25, f)
        with open(os.path.join(self.config.index_dir, "embeddings.npy"), 'wb') as f:
            np.save(f, self.embeddings)
        with open(os.path.join(self.config.index_dir, "chunks.pkl"), 'wb') as f:
            pickle.dump(self.chunks, f)

    def load(self):
        self.faiss_index = faiss.read_index(os.path.join(self.config.index_dir, "faiss.index"))
        with open(os.path.join(self.config.index_dir, "bm25.pkl"), 'rb') as f:
            self.bm25 = pickle.load(f)
        with open(os.path.join(self.config.index_dir, "embeddings.npy"), 'rb') as f:
            self.embeddings = np.load(f)
        with open(os.path.join(self.config.index_dir, "chunks.pkl"), 'rb') as f:
            self.chunks = pickle.load(f)
        print(f"索引加载完成，共 {len(self.chunks)} 个切片")

    def retrieve_bm25(self, query: str, top_k: int) -> Tuple[List[int], List[float]]:
        tokenized_query = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return top_indices.tolist(), [scores[i] for i in top_indices]

    def retrieve_vector(self, query: str, top_k: int) -> Tuple[List[int], List[float]]:
        query_emb = self.embed_model.encode([query], normalize_embeddings=True)[0]
        scores, indices = self.faiss_index.search(query_emb.reshape(1, -1).astype(np.float32), top_k)
        return indices[0].tolist(), scores[0].tolist()