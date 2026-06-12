# api.py
import os
# HF 国内镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import StreamingResponse
import uvicorn
from config import RAGConfig
from rag_engine import RAGEngine
from monitoring import MonitoringMiddleware
from pydantic import BaseModel
from typing import Dict, Optional
from datetime import datetime, timedelta
import asyncio

app = FastAPI(title="企业级RAG问答系统")
app.add_middleware(MonitoringMiddleware)

config = RAGConfig()
engine = RAGEngine(config)

try:
    engine.load_index()
    print("加载已有索引成功")
except:
    print("未找到索引，开始构建...")
    engine.build_index(incremental=True)
    print("索引构建完成")


@app.get("/rag/stream")
async def stream_rag(
        query: str = Query(..., description="用户问题"),
        session_id: str = Query("default", description="会话ID"),
        user_id: Optional[str] = Query(None, description="用户ID")
):
    async def event_stream():
        try:
            async for token in engine.ask_stream_with_memory(session_id, query, user_id):
                yield f"data: {token}\n\n"
            yield "data: [DONE]\n\n"
        except asyncio.TimeoutError:
            yield "data: [降级] 生成超时，请稍后重试。\n\n"
        except Exception as e:
            yield f"data: [降级] 服务错误: {str(e)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/health")
def health():
    return {"status": "ok"}


# A/B测试管理端点
class ExperimentConfig(BaseModel):
    experiment_name: str
    variant_a_config: Dict
    variant_b_config: Dict
    traffic_split: int = 50
    duration_hours: int = 24


@app.post("/ab/experiment/start")
async def start_experiment(config: ExperimentConfig):
    from database import ABTestExperiment
    from sqlalchemy import select

    async with engine.db_session_factory() as session:
        stmt = select(ABTestExperiment).where(ABTestExperiment.experiment_name == config.experiment_name)
        result = await session.execute(stmt)
        existing = result.scalar_one_or_none()
        if existing:
            raise HTTPException(status_code=400, detail="Experiment already exists")

        new_exp = ABTestExperiment(
            experiment_name=config.experiment_name,
            variant_a_config=config.variant_a_config,
            variant_b_config=config.variant_b_config,
            traffic_split=config.traffic_split,
            is_active=True,
            start_time=datetime.now(),
            end_time=datetime.now() + timedelta(hours=config.duration_hours)
        )
        session.add(new_exp)
        await session.commit()
        return {"message": f"Experiment '{config.experiment_name}' started",
                "traffic_split": f"{config.traffic_split}% → B组"}


@app.get("/ab/experiment/report/{experiment_name}")
async def get_experiment_report(experiment_name: str):
    report = await engine.ab_testing.get_experiment_report(experiment_name)
    return report
 

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)