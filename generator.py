# generator.py
import torch
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict, AsyncGenerator
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from monitoring import GENERATION_TOKENS

class Generator:
    def __init__(self, config):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.llm_model, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.llm_model,
            device_map=config.device,
            torch_dtype=torch.float16 if config.device == 'cuda' else torch.float32
        )
        self.model.eval()

    def _build_prompt(self, query: str, contexts: List[dict]) -> str:
        context_block = ""
        for idx, ctx in enumerate(contexts, start=1):
            meta = ctx['metadata']
            source = meta.get('source', 'unknown')
            page = meta.get('page', '')
            location = f"{source} page {page}" if page else source
            context_block += f"[{idx}] 来自 {location}:\n{ctx['text']}\n\n"
        system = (
            "你是一个严格基于文档回答的助手。你必须根据以下【参考文档】回答问题。"
            "每个句子末尾或每个事实后，用[索引号]标明来源。"
            "如果文档中没有相关信息，请回答“根据现有文档无法回答该问题”，不要编造。"
        )
        user = f"【参考文档】\n{context_block}\n问题：{query}\n答案："
        return f"{system}\n\n{user}"

    def _validate_answer(self, answer: str, num_contexts: int) -> tuple:
        refs = re.findall(r'\[(\d+)\]', answer)
        if not refs:
            return False, "答案缺少引用标记"
        for r in refs:
            if int(r) < 1 or int(r) > num_contexts:
                return False, f"存在越界引用 [{r}]"
        return True, answer

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=0.5, max=10),
           retry=retry_if_exception_type((RuntimeError, TimeoutError)))
    async def generate_stream(self, query: str, contexts: List[dict]) -> AsyncGenerator[str, None]:
        prompt = self._build_prompt(query, contexts)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_ids = inputs.input_ids
        attention_mask = inputs.attention_mask
        past_key_values = None
        generated = input_ids

        for _ in range(self.config.max_new_tokens):
            with torch.no_grad():
                outputs = self.model(
                    input_ids=generated if past_key_values is None else generated[:, -1:],
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    use_cache=True
                )
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            if next_token.item() == self.tokenizer.eos_token_id:
                break
            token_str = self.tokenizer.decode(next_token[0], skip_special_tokens=True)
            GENERATION_TOKENS.inc()
            yield token_str
            generated = torch.cat([generated, next_token], dim=-1)
            attention_mask = torch.cat([attention_mask, torch.ones((1,1), device=self.model.device)], dim=-1)

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=0.5, min=0.5, max=5))
    async def generate_with_validation(self, query: str, contexts: List[dict]) -> str:
        prompt = self._build_prompt(query, contexts)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
            repetition_penalty=self.config.repetition_penalty,
            do_sample=False
        )
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True).replace(prompt, "")
        valid, msg = self._validate_answer(answer, len(contexts))
        if not valid:
            # 重试一次（温度更低）
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=0.01,
                repetition_penalty=1.1,
                do_sample=False
            )
            answer2 = self.tokenizer.decode(outputs[0], skip_special_tokens=True).replace(prompt, "")
            valid2, _ = self._validate_answer(answer2, len(contexts))
            return answer2 if valid2 else f"【校验失败】{answer2}"
        return answer