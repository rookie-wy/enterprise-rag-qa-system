import uuid
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from typing import List, Dict, Optional, Tuple
import hashlib
import os
from config import RAGConfig
from chromadb.errors import NotFoundError


class ChromaStore:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.persist_dir = config.chroma_persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)

        # 生产环境使用 PersistentClient
        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=Settings(
                is_persistent=True,
                allow_reset=False,
                anonymized_telemetry=False
            )
        )

        # 使用BGE嵌入函数
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=config.embedding_model
        )

        self.collection = self._get_or_create_collection(config.chroma_collection_name)

    def _get_or_create_collection(self, name: str, metadata: Optional[Dict] = None):
        try:
            return self.client.get_collection(name=name)
        except NotFoundError:  # 改成捕获真实异常
            return self.client.create_collection(
                name=name,
                embedding_function=self.embedding_fn,
                metadata=metadata or {"hnsw:space": "cosine"}
            )

    def add_chunks(self, chunks: List[Dict]):
        batch_size = 5000  # 安全值，小于 Chroma 限制 5461
        total = len(chunks)
        for i in range(0, total, batch_size):
            batch = chunks[i:i + batch_size]
            ids = []
            documents = []
            metadatas = []
            for chunk in batch:
                unique_id = str(uuid.uuid4())
                ids.append(unique_id)
                documents.append(chunk['text'])
                meta = chunk['metadata'].copy()
                meta['hash'] = chunk.get('hash', '')
                metadatas.append(meta)
            self.collection.add(ids=ids, documents=documents, metadatas=metadatas)
        print(f"成功添加 {total} 个切片（分 {(total + batch_size - 1) // batch_size} 批）")

    def delete_by_source(self, source_path: str):
        self.collection.delete(where={"source": source_path})

    def search(self, query: str, top_k: int = 10,
               filter_dict: Optional[Dict] = None) -> Tuple[List[Dict], List[float]]:
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where=filter_dict
        )

        chunks = []
        scores = []
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                chunks.append({
                    'text': doc,
                    'metadata': metadata,
                    'hash': results['ids'][0][i] if results['ids'] else ''
                })
                scores.append(results['distances'][0][i] if results['distances'] else 1.0)
        return chunks, scores

    def get_collection_stats(self) -> Dict:
        return {
            'count': self.collection.count(),
            'name': self.collection.name,
            'persist_dir': self.persist_dir
        }

    def rebuild_from_chunks(self, chunks: List[Dict]):
        ids_to_delete = self.collection.get()['ids']
        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)
        self.add_chunks(chunks)