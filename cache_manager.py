import hashlib
import time
import pickle
from typing import Optional, Any
import redis

class CacheManager:
    def __init__(self, config):
        self.config = config
        self.enable_redis = config.enable_redis_cache
        self.ttl = config.cache_ttl_seconds
        self.max_mem_items = config.max_mem_cache_items
        self.redis_client = None
        if self.enable_redis:
            try:
                self.redis_client = redis.Redis.from_url(config.redis_url, decode_responses=False)
                self.redis_client.ping()
            except Exception as e:
                print(f"Redis不可用: {e}，将仅使用内存缓存")
                self.enable_redis = False
        self.mem_cache = {}

    def _key(self, prefix: str, obj: Any) -> str:
        if isinstance(obj, str):
            data = obj.encode('utf-8')
        else:
            data = pickle.dumps(obj)
        return f"{prefix}:{hashlib.md5(data).hexdigest()}"

    def get(self, prefix: str, obj: Any) -> Optional[Any]:
        key = self._key(prefix, obj)
        # 内存
        if key in self.mem_cache:
            value, expire = self.mem_cache[key]
            if expire > time.time():
                return value
            else:
                del self.mem_cache[key]
        # Redis
        if self.enable_redis:
            data = self.redis_client.get(key)
            if data:
                value = pickle.loads(data)
                self._set_mem(key, value, self.ttl)
                return value
        return None

    def set(self, prefix: str, obj: Any, value: Any):
        key = self._key(prefix, obj)
        if self.enable_redis:
            self.redis_client.setex(key, self.ttl, pickle.dumps(value))
        self._set_mem(key, value, self.ttl)

    def _set_mem(self, key: str, value: Any, ttl: int):
        if len(self.mem_cache) >= self.max_mem_items:
            # 淘汰最早的一半
            items = sorted(self.mem_cache.items(), key=lambda x: x[1][1])
            for k, _ in items[:len(items)//2]:
                del self.mem_cache[k]
        self.mem_cache[key] = (value, time.time() + ttl)

    def invalidate_pattern(self, pattern: str):
        keys_to_del = [k for k in self.mem_cache if k.startswith(pattern)]
        for k in keys_to_del:
            del self.mem_cache[k]
        if self.enable_redis:
            for k in self.redis_client.scan_iter(match=f"{pattern}:*"):
                self.redis_client.delete(k)