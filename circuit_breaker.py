# circuit_breaker.py
from circuitbreaker import CircuitBreaker
from functools import wraps
import asyncio

def create_breaker(failure_threshold=5, recovery_timeout=30, expected_exception=Exception):
    """工厂方法，创建同步/异步兼容的断路器"""
    return CircuitBreaker(failure_threshold=failure_threshold, recovery_timeout=recovery_timeout,
                          expected_exception=expected_exception)

class AsyncCircuitBreaker:
    """异步断路器包装器"""
    def __init__(self, failure_threshold=5, recovery_timeout=30):
        self.breaker = CircuitBreaker(failure_threshold=failure_threshold,
                                      recovery_timeout=recovery_timeout,
                                      expected_exception=Exception)

    async def call(self, func, *args, **kwargs):
        return await self.breaker.call_async(func, *args, **kwargs)