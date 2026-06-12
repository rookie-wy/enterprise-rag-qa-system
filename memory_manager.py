# memory_manager.py
import json
import asyncio
import redis.asyncio as redis
from typing import List, Dict, Optional, Tuple
from datetime import datetime
from config import RAGConfig
from database import ChatSession, ChatMessage, LongTermMemory
from sqlalchemy import select, func, update
from sqlalchemy.ext.asyncio import AsyncSession


class MemoryManager:
    def __init__(self, config: RAGConfig, db_session_factory, redis_client: redis.Redis):
        self.config = config
        self.db_session = db_session_factory
        self.redis = redis_client

        self.REDIS_SESSION_PREFIX = "chat:session:"
        self.REDIS_HISTORY_PREFIX = "chat:history:"
        self.REDIS_TTL = config.session_ttl_seconds

    async def get_or_create_session(self, session_id: str, user_id: Optional[str] = None) -> Dict:
        # Redis读取
        cached = await self.redis.get(f"{self.REDIS_SESSION_PREFIX}{session_id}")
        if cached:
            return json.loads(cached)

        async with self.db_session() as session:
            stmt = select(ChatSession).where(ChatSession.session_id == session_id)
            result = await session.execute(stmt)
            db_session = result.scalar_one_or_none()

            if db_session:
                session_data = {
                    'id': db_session.id,
                    'session_id': db_session.session_id,
                    'user_id': db_session.user_id,
                    'title': db_session.title,
                    'message_count': db_session.message_count
                }
                await self.redis.setex(
                    f"{self.REDIS_SESSION_PREFIX}{session_id}",
                    self.REDIS_TTL,
                    json.dumps(session_data)
                )
                return session_data

        return await self._create_new_session(session_id, user_id)

    async def _create_new_session(self, session_id: str, user_id: Optional[str]) -> Dict:
        async with self.db_session() as session:
            # 限制用户最大会话数
            if user_id:
                count_stmt = select(func.count()).select_from(ChatSession).where(ChatSession.user_id == user_id)
                count = await session.execute(count_stmt)
                if count.scalar() >= 100:
                    del_stmt = select(ChatSession).where(ChatSession.user_id == user_id).order_by(
                        ChatSession.updated_at).limit(5)
                    to_delete = await session.execute(del_stmt)
                    for sess in to_delete.scalars():
                        await session.delete(sess)

            new_session = ChatSession(session_id=session_id, user_id=user_id, title="新对话", message_count=0)
            session.add(new_session)
            await session.commit()
            await session.refresh(new_session)

            session_data = {
                'id': new_session.id,
                'session_id': new_session.session_id,
                'user_id': new_session.user_id,
                'title': new_session.title,
                'message_count': new_session.message_count
            }
            await self.redis.setex(
                f"{self.REDIS_SESSION_PREFIX}{session_id}",
                self.REDIS_TTL,
                json.dumps(session_data)
            )
            return session_data

    async def add_message(self, session_id: str, role: str, content: str,
                          is_completed: bool = True, metadata: Optional[Dict] = None,
                          tokens_used: int = 0, latency_ms: int = 0) -> int:
        session_data = await self.get_or_create_session(session_id)
        db_session_id = session_data['id']

        async with self.db_session() as session:
            max_order_stmt = select(func.coalesce(func.max(ChatMessage.message_order), 0)).where(
                ChatMessage.session_id == db_session_id
            )
            max_order = await session.execute(max_order_stmt)
            next_order = max_order.scalar() + 1

            new_message = ChatMessage(
                session_id=db_session_id,
                message_order=next_order,
                role=role,
                content=content,
                metadata_json=metadata or {},
                is_completed=is_completed,
                tokens_used=tokens_used,
                latency_ms=latency_ms
            )
            session.add(new_message)

            await session.execute(
                update(ChatSession).where(ChatSession.id == db_session_id).values(
                    message_count=ChatSession.message_count + 1,
                    updated_at=datetime.now()
                )
            )
            await session.commit()
            await session.refresh(new_message)

        # 更新Redis计数
        session_data['message_count'] += 1
        await self.redis.setex(
            f"{self.REDIS_SESSION_PREFIX}{session_id}",
            self.REDIS_TTL,
            json.dumps(session_data)
        )

        # 缓存最近消息到Redis List
        history_key = f"{self.REDIS_HISTORY_PREFIX}{session_id}"
        msg_item = json.dumps({'role': role, 'content': content, 'timestamp': datetime.now().isoformat()})
        await self.redis.lpush(history_key, msg_item)
        await self.redis.ltrim(history_key, 0, 19)
        await self.redis.expire(history_key, self.REDIS_TTL)

        return new_message.id

    async def update_message_completion(self, message_id: int, full_content: str):
        async with self.db_session() as session:
            stmt = select(ChatMessage).where(ChatMessage.id == message_id)
            result = await session.execute(stmt)
            msg = result.scalar_one()
            msg.content = full_content
            msg.is_completed = True
            await session.commit()

    async def get_conversation_history(self, session_id: str, limit: int = 10) -> List[Dict]:
        history_key = f"{self.REDIS_HISTORY_PREFIX}{session_id}"
        cached = await self.redis.lrange(history_key, 0, limit - 1)
        if cached:
            return [json.loads(item) for item in cached]

        session_data = await self.get_or_create_session(session_id)
        async with self.db_session() as session:
            stmt = select(ChatMessage).where(
                ChatMessage.session_id == session_data['id']
            ).order_by(ChatMessage.message_order.desc()).limit(limit)
            result = await session.execute(stmt)
            messages = result.scalars().all()

            history = []
            for msg in reversed(messages):
                history.append({
                    'role': msg.role,
                    'content': msg.content,
                    'timestamp': msg.created_at.isoformat() if msg.created_at else None
                })
            return history

    async def clear_session(self, session_id: str):
        await self.redis.delete(f"{self.REDIS_SESSION_PREFIX}{session_id}")
        await self.redis.delete(f"{self.REDIS_HISTORY_PREFIX}{session_id}")

        session_data = await self.get_or_create_session(session_id)
        async with self.db_session() as session:
            await session.execute(
                update(ChatMessage).where(ChatMessage.session_id == session_data['id']).values(
                    metadata_json={'deleted': True}
                )
            )
            await session.commit()

    async def get_relevant_memories(self, user_id: Optional[str], query: str, limit: int = 5) -> List[Dict]:
        if not user_id:
            return []
        async with self.db_session() as session:
            stmt = select(LongTermMemory).where(
                LongTermMemory.user_id == user_id
            ).order_by(LongTermMemory.confidence_score.desc()).limit(limit)
            result = await session.execute(stmt)
            memories = result.scalars().all()
            return [{'type': m.memory_type, 'content': m.content, 'confidence': m.confidence_score} for m in memories]