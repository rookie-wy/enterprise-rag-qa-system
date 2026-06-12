# document_processor.py
import os
import hashlib
import re
import json
import pickle
import pandas as pd
import fitz  # PyMuPDF
from typing import List, Dict, Any, Optional

# 大文件流式解析依赖
try:
    import ijson
    IJSON_AVAILABLE = True
except ImportError:
    IJSON_AVAILABLE = False
    print("Warning: ijson not installed. Large JSON arrays may cause memory issues.")

class DocumentProcessor:
    def __init__(self, config):
        self.config = config
        self.chunks = []

    # ==================== 公共接口 ====================
    def load_documents(self, file_path: str) -> List[Dict]:
        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.pdf':
            return self._load_pdf(file_path)
        elif ext == '.txt':
            return self._load_txt(file_path)
        elif ext == '.csv':
            return self._load_csv(file_path)
        elif ext == '.json':
            return self._load_json(file_path)
        else:
            raise ValueError(f"不支持的文件类型: {ext}")

    # ==================== 格式解析器 ====================
    def _load_pdf(self, path: str) -> List[Dict]:
        docs = []
        doc = fitz.open(path)
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text()
            if text.strip():
                docs.append({
                    'text': text,
                    'metadata': {'source': path, 'page': page_num, 'type': 'pdf'}
                })
        return docs

    def _load_txt(self, path: str) -> List[Dict]:
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
        return [{'text': text, 'metadata': {'source': path, 'type': 'txt'}}]

    def _load_csv(self, path: str) -> List[Dict]:
        df = pd.read_csv(path)
        docs = []
        for idx, row in df.iterrows():
            row_text = '，'.join([f"{col}: {val}" for col, val in row.items()])
            docs.append({
                'text': row_text,
                'metadata': {'source': path, 'row': idx, 'type': 'csv'}
            })
        return docs

    # ==================== JSON 核心解析（支持数组、JSONL、流式） ====================
    def _load_json(self, path: str) -> List[Dict]:
        """智能 JSON 解析：自动检测格式（数组 / JSONL），大文件自动流式"""
        file_size = os.path.getsize(path)
        # 检测是否为 JSONL（第一行是有效对象且不以 '[' 开头）
        is_jsonl = False
        try:
            with open(path, 'r', encoding='utf-8') as f:
                first_line = f.readline().strip()
                if first_line and not first_line.startswith('['):
                    json.loads(first_line)  # 尝试解析
                    is_jsonl = True
        except:
            pass

        if is_jsonl:
            print(f"检测到 JSONL 格式，使用逐行解析...")
            return self._load_jsonl(path)

        # 标准 JSON 数组：大文件用 ijson 流式，小文件一次性加载
        use_stream = (file_size > 100 * 1024 * 1024) and IJSON_AVAILABLE
        if use_stream:
            print(f"检测到大文件 ({file_size / (1024*1024):.1f}MB)，使用流式解析...")
            return self._load_json_stream(path)
        else:
            if file_size > 100 * 1024 * 1024 and not IJSON_AVAILABLE:
                print(f"警告：文件 {path} 较大，但 ijson 未安装，将使用内存加载，可能内存不足。")
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return self._parse_json_data(data, path)

    def _load_jsonl(self, path: str) -> List[Dict]:
        """逐行解析 JSONL 文件（每行一个 JSON 对象），内存恒定"""
        all_chunks = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    chunks = self._process_record(record, path)
                    all_chunks.extend(chunks)
                except json.JSONDecodeError as e:
                    print(f"警告：第 {line_num} 行 JSON 解析失败: {e}")
                    continue
        print(f"JSONL 解析完成，共处理 {len(all_chunks)} 个切片")
        return all_chunks

    def _load_json_stream(self, path: str) -> List[Dict]:
        """流式解析超大 JSON 数组（需要 ijson）"""
        if not IJSON_AVAILABLE:
            raise RuntimeError("ijson not installed, cannot stream large JSON array.")
        all_chunks = []
        try:
            with open(path, 'rb') as f:
                for record in ijson.items(f, 'item'):
                    chunks = self._process_record(record, path)
                    all_chunks.extend(chunks)
            print(f"流式解析完成，共处理 {len(all_chunks)} 个切片")
            return all_chunks
        except ijson.common.IncompleteJSONError:
            # 可能根不是数组，尝试 'data.item'
            try:
                with open(path, 'rb') as f:
                    for record in ijson.items(f, 'data.item'):
                        chunks = self._process_record(record, path)
                        all_chunks.extend(chunks)
                print(f"流式解析完成 (data.item)，共处理 {len(all_chunks)} 个切片")
                return all_chunks
            except Exception as e2:
                print(f"流式解析失败: {e2}，回退到内存加载")
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                return self._parse_json_data(data, path)
        except Exception as e:
            print(f"流式解析异常: {e}，回退到内存加载")
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return self._parse_json_data(data, path)

    def _parse_json_data(self, data: Any, path: str) -> List[Dict]:
        """解析已加载到内存的 JSON 数据（小文件或回退）"""
        if isinstance(data, list) and len(data) > 0:
            first = data[0]
            if 'documents' in first and 'question' in first:
                return self._load_json_qa_pairs(data, path)
        if isinstance(data, dict) and 'documents' in data and 'question' in data:
            return self._load_json_qa_pairs([data], path)
        return self._load_json_generic(data, path)

    def _load_json_qa_pairs(self, data: List[Dict], source_path: str) -> List[Dict]:
        """批量处理问答对格式的 JSON（用于小文件）"""
        all_chunks = []
        for record in data:
            chunks = self._process_record(record, source_path)
            all_chunks.extend(chunks)
        return all_chunks

    def _process_record(self, record: Dict, source_path: str) -> List[Dict]:
        """处理单条记录，返回切片列表（供流式或批量调用）"""
        all_chunks = []
        record_id = record.get('id', '')
        question = record.get('question', '')
        answer = record.get('answer', '')
        yesno_answer = record.get('yesno_answer', '')
        documents = record.get('documents', [])

        # 1. 处理 documents 中的每个 paragraph
        for doc_idx, doc in enumerate(documents):
            title = doc.get('title', '')
            paragraphs = doc.get('paragraphs', [])
            for para_idx, para_text in enumerate(paragraphs):
                if not para_text or not para_text.strip():
                    continue
                chunk = {
                    'text': para_text.strip(),
                    'metadata': {
                        'source': source_path,
                        'record_id': record_id,
                        'question': question,
                        'answer': answer,
                        'yesno_answer': yesno_answer,
                        'doc_title': title,
                        'doc_index': doc_idx,
                        'paragraph_index': para_idx,
                        'type': 'json_qa_paragraph'
                    }
                }
                chunk['hash'] = hashlib.md5(
                    f"{source_path}_{record_id}_{doc_idx}_{para_idx}".encode()
                ).hexdigest()
                all_chunks.append(chunk)

        # 2. 可选：将 (question+answer) 作为一个独立切片
        if getattr(self.config, 'enable_qa_pair_chunking', True) and question and answer:
            qa_text = f"问题：{question}\n答案：{answer}"
            qa_chunk = {
                'text': qa_text,
                'metadata': {
                    'source': source_path,
                    'record_id': record_id,
                    'question': question,
                    'answer': answer,
                    'yesno_answer': yesno_answer,
                    'type': 'json_qa_pair'
                },
                'hash': hashlib.md5(f"{source_path}_{record_id}_qa".encode()).hexdigest()
            }
            all_chunks.append(qa_chunk)

        return all_chunks

    def _load_json_generic(self, data: Any, path: str) -> List[Dict]:
        """通用递归解析（非问答对格式）"""
        docs = []
        if isinstance(data, list):
            for idx, item in enumerate(data):
                text = self._json_to_text(item)
                docs.append({
                    'text': text,
                    'metadata': {'source': path, 'index': idx, 'type': 'json_array_item'}
                })
        elif isinstance(data, dict):
            text = self._json_to_text(data)
            docs.append({
                'text': text,
                'metadata': {'source': path, 'type': 'json_object'}
            })
        else:
            docs.append({
                'text': str(data),
                'metadata': {'source': path, 'type': 'json_primitive'}
            })
        return docs

    def _json_to_text(self, obj: Any, parent_key: str = '') -> str:
        """递归将任意 JSON 转为自然语言文本"""
        if isinstance(obj, dict):
            items = []
            for k, v in obj.items():
                prefix = f"{parent_key}.{k}" if parent_key else k
                items.append(self._json_to_text(v, prefix))
            return ", ".join(items)
        elif isinstance(obj, list):
            return ", ".join([self._json_to_text(item, parent_key) for item in obj])
        elif obj is None:
            return "空值"
        else:
            if parent_key:
                return f"{parent_key}: {obj}"
            else:
                return str(obj)

    # ==================== 切片与增量索引 ====================
    def _smart_chunk(self, text: str, metadata: Dict) -> List[Dict]:
        """语义分块：按句子边界且长度不超过 chunk_size"""
        sentences = re.split(r'(?<=[。！？；\n])', text)
        chunks = []
        current_chunk = ""
        for sent in sentences:
            if len(current_chunk) + len(sent) <= self.config.chunk_size:
                current_chunk += sent
            else:
                if current_chunk:
                    chunk_hash = hashlib.md5(current_chunk.encode()).hexdigest()
                    chunks.append({
                        'text': current_chunk.strip(),
                        'metadata': metadata.copy(),
                        'hash': chunk_hash
                    })
                current_chunk = sent
        if current_chunk:
            chunk_hash = hashlib.md5(current_chunk.encode()).hexdigest()
            chunks.append({
                'text': current_chunk.strip(),
                'metadata': metadata.copy(),
                'hash': chunk_hash
            })
        return chunks

    @staticmethod
    def get_file_md5(file_path: str) -> str:
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def _save_chunks_to_disk(self, chunks: List[Dict]):
        with open(self.config.chunks_cache_path, "wb") as f:
            pickle.dump(chunks, f)

    def _load_chunks_from_disk(self) -> List[Dict]:
        if os.path.exists(self.config.chunks_cache_path):
            with open(self.config.chunks_cache_path, "rb") as f:
                return pickle.load(f)
        return []

    def build_chunks_incremental(self) -> List[Dict]:
        """增量构建切片：仅处理新增/修改的文件"""
        import json as jsonlib
        if os.path.exists(self.config.manifest_path):
            with open(self.config.manifest_path, "r", encoding="utf-8") as f:
                old_manifest = jsonlib.load(f)
        else:
            old_manifest = {}

        current_files = {}
        for file in os.listdir(self.config.data_dir):
            file_path = os.path.join(self.config.data_dir, file)
            if not os.path.isfile(file_path):
                continue
            current_files[file_path] = self.get_file_md5(file_path)

        changed_files = []
        for file_path, md5 in current_files.items():
            old_md5 = old_manifest.get(file_path)
            if old_md5 != md5:
                changed_files.append(file_path)

        removed_files = [fp for fp in old_manifest if fp not in current_files]

        all_chunks = self._load_chunks_from_disk()

        if removed_files:
            all_chunks = [c for c in all_chunks if c['metadata'].get('source') not in removed_files]

        for file_path in changed_files:
            all_chunks = [c for c in all_chunks if c['metadata'].get('source') != file_path]
            raw_docs = self.load_documents(file_path)
            for doc in raw_docs:
                chunks = self._smart_chunk(doc['text'], doc['metadata'])
                all_chunks.extend(chunks)

        with open(self.config.manifest_path, "w", encoding="utf-8") as f:
            jsonlib.dump(current_files, f, indent=2)

        self._save_chunks_to_disk(all_chunks)
        self.chunks = all_chunks
        return all_chunks

    def build_chunks_full(self) -> List[Dict]:
        """全量重建切片"""
        all_chunks = []
        for file in os.listdir(self.config.data_dir):
            file_path = os.path.join(self.config.data_dir, file)
            if not os.path.isfile(file_path):
                continue
            raw_docs = self.load_documents(file_path)
            for doc in raw_docs:
                chunks = self._smart_chunk(doc['text'], doc['metadata'])
                all_chunks.extend(chunks)
        self._save_chunks_to_disk(all_chunks)
        self.chunks = all_chunks
        return all_chunks