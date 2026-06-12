# ab_testing.py
import hashlib
from typing import Dict, Any, Optional, Tuple
from datetime import datetime
from config import RAGConfig
from sqlalchemy import select


class ABTestManager:
    def __init__(self, config: RAGConfig, db_session_factory):
        self.config = config
        self.db_session = db_session_factory

    async def get_variant(self, user_id: str, experiment_name: str) -> Tuple[str, Dict]:
        from database import ABTestAssignment, ABTestExperiment

        async with self.db_session() as session:
            # 查询已有分组
            assign_stmt = select(ABTestAssignment).where(
                ABTestAssignment.user_id == user_id,
                ABTestAssignment.experiment_name == experiment_name
            )
            result = await session.execute(assign_stmt)
            assignment = result.scalar_one_or_none()

            if assignment:
                variant = assignment.variant
                exp_stmt = select(ABTestExperiment).where(
                    ABTestExperiment.experiment_name == experiment_name,
                    ABTestExperiment.is_active == True
                )
                exp_result = await session.execute(exp_stmt)
                experiment = exp_result.scalar_one_or_none()
                if experiment:
                    config = experiment.variant_a_config if variant == 'A' else experiment.variant_b_config
                    return variant, config
                return variant, {}

            # 获取实验配置
            exp_stmt = select(ABTestExperiment).where(
                ABTestExperiment.experiment_name == experiment_name,
                ABTestExperiment.is_active == True
            )
            exp_result = await session.execute(exp_stmt)
            experiment = exp_result.scalar_one_or_none()
            if not experiment:
                return 'A', {}

            # 一致性哈希分配
            hash_val = int(hashlib.md5(f"{user_id}_{experiment_name}".encode()).hexdigest()[:8], 16)
            split_point = experiment.traffic_split * 65535 // 100
            variant = 'A' if hash_val < split_point else 'B'

            # 保存分配
            new_assignment = ABTestAssignment(
                user_id=user_id,
                experiment_name=experiment_name,
                variant=variant
            )
            session.add(new_assignment)
            await session.commit()

            config = experiment.variant_a_config if variant == 'A' else experiment.variant_b_config
            return variant, config

    async def record_metric(self, experiment_name: str, variant: str, metric_name: str, value: float):
        from database import ABTestExperiment

        async with self.db_session() as session:
            exp_stmt = select(ABTestExperiment).where(ABTestExperiment.experiment_name == experiment_name)
            result = await session.execute(exp_stmt)
            experiment = result.scalar_one_or_none()
            if experiment:
                metrics = experiment.metrics or {}
                if metric_name not in metrics:
                    metrics[metric_name] = {'A': [], 'B': []}
                metrics[metric_name][variant].append(value)
                experiment.metrics = metrics
                await session.commit()

    async def get_experiment_report(self, experiment_name: str) -> Dict:
        from database import ABTestExperiment

        async with self.db_session() as session:
            exp_stmt = select(ABTestExperiment).where(ABTestExperiment.experiment_name == experiment_name)
            result = await session.execute(exp_stmt)
            experiment = result.scalar_one_or_none()
            if not experiment:
                return {}

            metrics = experiment.metrics or {}
            report = {
                'experiment_name': experiment_name,
                'is_active': experiment.is_active,
                'traffic_split': experiment.traffic_split,
                'start_time': experiment.start_time.isoformat() if experiment.start_time else None,
                'metrics': {}
            }
            for metric_name, values in metrics.items():
                group_a = values.get('A', [])
                group_b = values.get('B', [])
                report['metrics'][metric_name] = {
                    'A': {
                        'count': len(group_a),
                        'mean': sum(group_a) / len(group_a) if group_a else 0,
                        'p50': sorted(group_a)[len(group_a) // 2] if group_a else 0
                    },
                    'B': {
                        'count': len(group_b),
                        'mean': sum(group_b) / len(group_b) if group_b else 0,
                        'p50': sorted(group_b)[len(group_b) // 2] if group_b else 0
                    }
                }
            return report