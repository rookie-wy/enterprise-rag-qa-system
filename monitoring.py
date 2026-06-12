# monitoring.py
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from starlette.responses import Response
from starlette.middleware.base import BaseHTTPMiddleware
import time

# 指标定义
REQUEST_COUNT = Counter('rag_requests_total', 'Total requests', ['method', 'endpoint', 'status'])
REQUEST_LATENCY = Histogram('rag_request_duration_seconds', 'Request latency', ['endpoint'])
CACHE_HIT = Counter('rag_cache_hits_total', 'Cache hits', ['cache_type'])
DEGRADATION_COUNT = Counter('rag_degradation_total', 'Degradation events', ['reason'])
ACTIVE_REQUESTS = Gauge('rag_active_requests', 'Active requests')
RETRIEVAL_LATENCY = Histogram('rag_retrieval_duration_seconds', 'Retrieval latency')
RERANK_LATENCY = Histogram('rag_rerank_duration_seconds', 'Rerank latency')
GENERATION_TOKENS = Counter('rag_generation_tokens_total', 'Generated tokens')
MODEL_ERRORS = Counter('rag_model_errors_total', 'Model errors', ['model_name'])

class MonitoringMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        ACTIVE_REQUESTS.inc()
        start = time.time()
        response = await call_next(request)
        latency = time.time() - start
        REQUEST_LATENCY.labels(endpoint=request.url.path).observe(latency)
        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=request.url.path,
            status=response.status_code
        ).inc()
        ACTIVE_REQUESTS.dec()
        return response

def record_cache_hit(cache_type: str):
    CACHE_HIT.labels(cache_type=cache_type).inc()

def record_degradation(reason: str):
    DEGRADATION_COUNT.labels(reason=reason).inc()

def record_model_error(model_name: str):
    MODEL_ERRORS.labels(model_name=model_name).inc()