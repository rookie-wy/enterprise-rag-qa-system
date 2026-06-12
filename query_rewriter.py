# query_rewriter.py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List

class QueryRewriter:
    def __init__(self, config):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.llm_model, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.llm_model,
            device_map=config.device,
            torch_dtype=torch.float16 if config.device == 'cuda' else torch.float32
        )
        self.model.eval()

    def rewrite(self, query: str) -> List[str]:
        prompt = f"""你是一个查询改写助手。将用户问题改写为{self.config.rewrite_num_variants}个不同表达但语义相同的短句，每行一个。不要添加额外解释。
原始问题：{query}
改写结果："""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=128,
                temperature=0.2,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.0
            )
        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        lines = result.split("\n")
        variants = []
        for line in lines:
            line = line.strip()
            if line and not line.startswith(("原始问题", "改写结果", "你是一个")):
                variants.append(line)
        if not variants:
            variants = [query]
        return variants[:self.config.rewrite_num_variants]