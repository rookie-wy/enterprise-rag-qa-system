# database.py
from sqlalchemy import (
    Column, Integer, String, Text, DateTime, Boolean, JSON, ForeignKey, Index
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
from typing import Optional

Base = declarative_base()


class ChatSession(Base):
    __tablename__ = "rag_chat_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), unique=True, nullable=False, index=True)
    user_id = Column(String(64), nullable=True, index=True)
    title = Column(String(200), default="新对话")
    knowledge_base_ids = Column(JSON, default=list)
    message_count = Column(Integer, default=0)
    is_pinned = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    messages = relationship("ChatMessage", back_populates="session", cascade="all, delete-orphan")


class ChatMessage(Base):
    __tablename__ = "rag_chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(Integer, ForeignKey("rag_chat_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    message_order = Column(Integer, nullable=False)
    role = Column(String(20), nullable=False)  # 'user' 或 'assistant'
    content = Column(Text, nullable=False)
    metadata_json = Column(JSON, default=dict)
    is_completed = Column(Boolean, default=True)
    tokens_used = Column(Integer, default=0)
    latency_ms = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.now)

    session = relationship("ChatSession", back_populates="messages")


class LongTermMemory(Base):
    __tablename__ = "rag_long_term_memories"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(64), nullable=True, index=True)
    memory_type = Column(String(32), default="fact")  # fact, preference, episode
    content = Column(Text, nullable=False)
    embedding = Column(Text, nullable=True)
    source_session_id = Column(String(64), nullable=True)
    confidence_score = Column(Integer, default=70)
    access_count = Column(Integer, default=0)
    last_accessed = Column(DateTime, default=datetime.now)
    created_at = Column(DateTime, default=datetime.now)

    __table_args__ = (
        Index('idx_user_type', 'user_id', 'memory_type'),
    )


class ABTestExperiment(Base):
    __tablename__ = "rag_ab_test_experiments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    experiment_name = Column(String(100), unique=True, nullable=False)
    variant_a_config = Column(JSON, nullable=False)
    variant_b_config = Column(JSON, nullable=False)
    traffic_split = Column(Integer, default=50)
    is_active = Column(Boolean, default=True)
    start_time = Column(DateTime, nullable=False)
    end_time = Column(DateTime, nullable=True)
    metrics = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.now)


class ABTestAssignment(Base):
    __tablename__ = "rag_ab_test_assignments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(64), nullable=False, index=True)
    experiment_name = Column(String(100), nullable=False, index=True)
    variant = Column(String(1), nullable=False)  # 'A' 或 'B'
    assigned_at = Column(DateTime, default=datetime.now)

    __table_args__ = (
        Index('idx_user_experiment', 'user_id', 'experiment_name', unique=True),
    )


def init_db(db_url: str):
    """同步初始化数据库表（用于脚本）"""
    from sqlalchemy import create_engine
    sync_url = db_url.replace("postgresql+asyncpg://", "postgresql://")
    engine = create_engine(sync_url, pool_size=10, max_overflow=20)
    Base.metadata.create_all(engine)
    return engine