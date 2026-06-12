## Enterprise RAG QA System

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-green)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**生产级、全链路企业知识库问答系统**，基于检索增强生成（RAG）架构，专为私有化部署设计。支持多格式文档解析、混合检索、多轮对话记忆、强制溯源、自校验、缓存、熔断降级、A/B测试及可观测性，提供 Docker Compose 一键部署。

---

## 📌 核心特性

| 类别 | 特性 |
|------|------|
| **文档处理** | PDF / TXT / CSV / JSON / JSONL 解析；智能语义分块；MD5 增量索引；超大 JSON 流式读取 |
| **检索引擎** | Chroma 向量检索 + BM25 关键词检索；RRF 融合；BGE 重排序；元数据过滤 |
| **生成与溯源** | 强制引用来源（[序号]）；正则自校验；二次生成兜底；流式 SSE 输出 |
| **多轮对话记忆** | Redis 短期会话缓存（TTL 30min）；PostgreSQL 长期持久化；跨会话知识沉淀 |
| **高可用与稳定性** | 二级缓存（内存+Redis）；LLM / 重排序独立断路器；指数退避重试；降级策略 |
| **可观测性** | Prometheus 指标（请求数、延迟、缓存命中、降级次数）；结构化日志；健康检查 |
| **实验与评估** | 一致性哈希 A/B 分流；动态参数配置；RAGAS 离线评估（忠实度、相关性、召回率） |
| **部署** | Docker Compose 一键启动；支持 GPU/CPU；模型缓存持久化 |

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                      API Gateway (FastAPI)                   │
│  /rag/stream (SSE)  /health  /metrics  /ab/experiment       │
├─────────────────────────────────────────────────────────────┤
│                       RAG Core Engine                        │
│  Query Rewriting → Hybrid Search → RRF Fusion → Rerank → LLM │
├─────────────────────────────────────────────────────────────┤
│               Memory & State Management                      │
│  Short-term (Redis)  │  Long-term (PostgreSQL)  │  Session  │
├─────────────────────────────────────────────────────────────┤
│                         Storage Layer                        │
│  Chroma (Vector)  │  PostgreSQL  │  Redis  │  FAISS (BM25)  │
├─────────────────────────────────────────────────────────────┤
│                   Infrastructure & Ops                       │
│  Circuit Breaker  │  Retry  │  Prometheus  │  Cache  │  Log  │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 快速开始

### 前置条件

- Docker & Docker Compose
- 内存 ≥ 8 GB（推荐 16 GB）
- 磁盘空间 ≥ 10 GB（用于模型缓存和索引）

### 一键部署

```bash
# 克隆仓库
git clone https://github.com/your-username/enterprise-rag-qa-system.git
cd enterprise-rag-qa-system

# 启动所有服务（PostgreSQL、Redis、RAG App）
docker-compose up -d

# 查看日志（首次启动会下载模型并构建索引，约 5-10 分钟）
docker-compose logs -f rag_app
```

服务启动后，访问：
- API 服务：`http://localhost:8000`
- 交互式文档：`http://localhost:8000/docs`
- Prometheus 指标：`http://localhost:8000/metrics`

### 测试问答

```bash
curl -N "http://localhost:8000/rag/stream?query=$recycle.bin文件夹可以删除么&session_id=test"
```

预期返回 SSE 流式数据，每个事实后附带 `[1]` 等引用标记。

### 停止服务

```bash
docker-compose down
# 如需完全清理数据卷（数据库、索引、模型缓存）
docker-compose down -v
```

---

## 📚 使用指南

### 1. 数据准备

将文档文件放入 `./data` 目录（支持 `.pdf`、`.txt`、`.csv`、`.json`、`.jsonl`）。系统会**自动增量索引**（基于文件 MD5）。

**JSONL 格式示例**（每行一个问答对）：

```json
{"id": 1, "question": "什么是RAG？", "answer": "检索增强生成...", "documents": [{"title": "RAG介绍", "paragraphs": ["RAG是一种..."]}]}
```

### 2. 多轮对话

使用相同的 `session_id` 可维持对话历史，系统自动注入最近上下文：

```bash
curl -N "http://localhost:8000/rag/stream?query=什么是回收站&session_id=user123"
curl -N "http://localhost:8000/rag/stream?query=它占用空间怎么办&session_id=user123"
```

### 3. A/B 测试

启动实验（配置会存入 PostgreSQL）：

```bash
curl -X POST http://localhost:8000/ab/experiment/start \
  -H "Content-Type: application/json" \
  -d '{
    "experiment_name": "rag_retrieval_strategy",
    "variant_a_config": {"hybrid_top_k": 30, "rerank_top_k": 3},
    "variant_b_config": {"hybrid_top_k": 50, "rerank_top_k": 5, "enable_query_rewrite": true},
    "traffic_split": 50,
    "duration_hours": 24
  }'
```

获取实验报告：

```bash
curl http://localhost:8000/ab/experiment/report/rag_retrieval_strategy
```

### 4. 离线评估（RAGAS）

准备测试集 `testset.json`（格式见 `evaluator.py` 说明），然后运行：

```bash
pip install ragas datasets
python evaluator.py
```

输出示例：
```
{'faithfulness': 0.89, 'answer_relevancy': 0.92, 'context_recall': 0.85}
```

---

## ⚙️ 配置说明

主要参数在 `config.py` 中调整，支持环境变量覆盖：

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `POSTGRES_URL` | PostgreSQL 连接串 | `postgresql+asyncpg://rag_user:rag_pass@postgres:5432/rag_db` |
| `REDIS_URL` | Redis 连接串 | `redis://redis:6379/0` |
| `CHUNK_SIZE` | 切片最大字符数 | 512 |
| `HYBRID_TOP_K` | 混合检索召回数 | 50 |
| `RERANK_TOP_K` | 重排序后送入生成数 | 5 |
| `ENABLE_QUERY_REWRITE` | 是否启用查询改写 | True |
| `ENABLE_QA_PAIR_CHUNKING` | 是否将 QA 对单独切片 | True |

---

## 🛠️ 开发与本地运行（非 Docker）

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

# 安装依赖
pip install -r requirements.txt

# 启动 PostgreSQL 和 Redis（例如通过 Docker）
docker run -d --name postgres -e POSTGRES_USER=rag_user -e POSTGRES_PASSWORD=rag_pass -e POSTGRES_DB=rag_db -p 5432:5432 postgres:15
docker run -d --name redis -p 6379:6379 redis:7-alpine

# 初始化数据库并构建索引
python init_and_build.py

# 启动 API
python api.py
```

---

## 📊 性能优化亮点

| 优化点 | 实现 | 效果 |
|--------|------|------|
| **增量索引** | 文件 MD5 比对 | 二次构建秒级 |
| **二级缓存** | 内存 LRU + Redis | 缓存命中后延迟 < 200 ms |
| **流式生成** | SSE | 首 token 时间 < 1.5 s |
| **断路器** | circuitbreaker | 故障自愈，可用性 99.9%+ |
| **超大 JSON** | ijson 流式解析 | 内存恒定，支持 GB 级文件 |
| **批量向量化** | batch_size 调节 | GPU 吞吐提升 5 倍 |

---

## 📁 项目结构

```
enterprise-rag-qa-system/
├── api.py                    # FastAPI 入口
├── config.py                 # 全局配置
├── document_processor.py     # 文档解析、切片、增量索引
├── chroma_store.py           # Chroma 向量库封装
├── indexer.py                # BM25 + FAISS 索引
├── query_rewriter.py         # 查询改写
├── retriever.py              # 混合检索 + 重排序
├── generator.py              # 生成、自校验、流式
├── cache_manager.py          # 二级缓存
├── circuit_breaker.py        # 熔断器
├── monitoring.py             # Prometheus 监控
├── memory_manager.py         # 多轮对话记忆
├── database.py               # PostgreSQL 表定义
├── ab_testing.py             # A/B 测试管理
├── rag_engine.py             # RAG 核心引擎
├── evaluator.py              # RAGAS 评估
├── init_and_build.py         # 一键初始化脚本
├── requirements.txt          # 依赖列表
├── Dockerfile                # 镜像构建
├── docker-compose.yml        # 服务编排
├── .gitignore                # Git 忽略规则
├── data/                     # 文档存放目录（用户准备）
├── index/                    # 索引持久化目录（自动生成）
└── README.md                 # 本文档
```

---

## 🤝 贡献与支持

- 欢迎提交 Issue 和 Pull Request
- 如需企业级定制（国产化适配、高可用集群等），请联系维护者

---

## 📄 许可证

[MIT License](LICENSE)
