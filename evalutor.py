# evaluator.py
import json
import asyncio
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall
from config import RAGConfig
from rag_engine import RAGEngine

class RAGEvaluator:
    def __init__(self, testset_path: str):
        self.config = RAGConfig()
        self.engine = RAGEngine(self.config)
        try:
            self.engine.load_index()
        except:
            self.engine.build_index(incremental=True)
        with open(testset_path, 'r', encoding='utf-8') as f:
            self.testset = json.load(f)

    async def get_answer_and_contexts(self, question: str):
        # 非流式获取答案（用于评估）
        # 这里简化：直接调用生成并取前5个检索结果
        queries = [question]
        all_chunks = {}
        for q in queries:
            chunks, _ = self.engine.retriever.hybrid_search(q, top_k=5)
            for ch in chunks:
                all_chunks[ch['hash']] = ch
        contexts = [ch['text'] for ch in list(all_chunks.values())[:5]]
        answer = await self.engine.generator.generate_with_validation(question, list(all_chunks.values())[:5])
        return answer, contexts

    def run_evaluation(self):
        data = []
        for item in self.testset:
            answer, contexts = asyncio.run(self.get_answer_and_contexts(item['question']))
            data.append({
                "question": item['question'],
                "answer": answer,
                "contexts": contexts,
                "ground_truth": item['ground_truth_answer']
            })
        dataset = Dataset.from_list(data)
        result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_recall])
        print("评估结果：", result)
        with open("eval_report.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

if __name__ == "__main__":
    evaluator = RAGEvaluator("tests/testset.json")
    evaluator.run_evaluation()