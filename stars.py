from __future__ import annotations
import os

pwd_hf_cache = os.path.join(os.getcwd(), 'hf_cache')
os.environ['HF_HOME'] = pwd_hf_cache

from dataclasses import dataclass, field
from typing import List
import logging
import argparse
import json
import random
import math
import yaml

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    GenerationConfig,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s", level=logging.INFO
)

@dataclass
class LLMGenerator:

    model_name: str
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    device: str = "cuda"
    dtype: torch.dtype = torch.float16

    tokenizer: AutoTokenizer = field(init=False)
    model: AutoModelForCausalLM = field(init=False)

    def __post_init__(self) -> None:
        logger.info(f"Loading base LLM: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained (
            self.model_name,
            torch_dtype=self.dtype,
            device_map="auto",
        )
        self.model.eval()

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int = 64) -> torch.Tensor:
        """Generate *exactly* `max_new_tokens` new tokens given `prompt_ids`."""
        gen_cfg = GenerationConfig(
            do_sample=True,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            repetition_penalty=self.repetition_penalty,
            max_new_tokens=max_new_tokens,
            min_new_tokens=max_new_tokens,  
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        attention_mask = torch.ones_like(prompt_ids)
        out = self.model.generate(prompt_ids, attention_mask=attention_mask, generation_config=gen_cfg)
        return out[0, prompt_ids.shape[1]:]


@dataclass
class RewardScorer:
    model_name: str
    device: str = "cuda"
    dtype: torch.dtype = torch.float32

    tokenizer: AutoTokenizer = field(init=False)
    model: AutoModelForSequenceClassification = field(init=False)

    def __post_init__(self) -> None:
        logger.info(f"Loading reward model: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            torch_dtype=self.dtype,
            device_map="auto",
        )
        self.model.eval()

    @torch.no_grad()
    def score(self, prompt: str, completion: str) -> float:
        print(f"Scoring prompt: '{prompt}' with completion: '{completion}'")
        inputs = self.tokenizer(
            prompt,
            completion,
            return_tensors="pt",
            truncation=True,
            max_length=512, 
            padding="max_length"
        ).to(self.model.device)
        logits = self.model(**inputs).logits.squeeze(0)
        return torch.sigmoid(logits).item()


@dataclass
class RejectionSampler:
    generator: LLMGenerator
    scorer: RewardScorer
    segment_size: int
    max_attempts: int
    max_new_tokens: int
    alpha: float
    beta: float
    reward_threshold: float

    def run(self, prompt: str) -> str:
        initial_full_prompt_text = prompt
        q_marker = "Question: "
        a_marker = " Answer: "
        
        question_text_for_scorer = initial_full_prompt_text 
        initial_answer_text_segment = "" 

        try:
            q_start_index = initial_full_prompt_text.find(q_marker)
            if q_start_index != -1:
                text_after_q_marker = initial_full_prompt_text[q_start_index + len(q_marker):]
                a_start_index_in_suffix = text_after_q_marker.find(a_marker)
                if a_start_index_in_suffix != -1:
                    question_text_for_scorer = text_after_q_marker[:a_start_index_in_suffix]
                    initial_answer_text_segment = text_after_q_marker[a_start_index_in_suffix + len(a_marker):]
                else: 
                    question_text_for_scorer = text_after_q_marker
                    logger.warning(
                        f"Prompt '{initial_full_prompt_text}' has '{q_marker}' but no subsequent '{a_marker}'. "
                        f"Using '{question_text_for_scorer}' as question and empty answer prefix for scorer."
                    )
            else: # No " ###Question: "
                logger.warning(
                    f"Prompt '{initial_full_prompt_text}' does not contain '{q_marker}'. "
                    f"Using the full prompt as the question for scorer, and empty answer prefix."
                )
        except Exception as e:
            logger.error(
                f"Error parsing prompt '{initial_full_prompt_text}': {e}. "
                f"Falling back to using full prompt as question and empty initial answer for scorer."
            )
            question_text_for_scorer = initial_full_prompt_text 
            initial_answer_text_segment = "" 

        current_llm_generation_context = initial_full_prompt_text
        prompt_ids = self.generator.tokenizer(current_llm_generation_context, return_tensors="pt").input_ids.to(
            self.generator.model.device
        )
        produced_chunks: List[str] = [] 
        total_generated = 0
        t = 0
        r_x = self.scorer.score(question_text_for_scorer, "")
        r0 = (1 - self.alpha) * r_x + (self.alpha * self.reward_threshold)
        
        while total_generated < self.max_new_tokens:
            attempts_info = []  
            threshold = r0 + t * (self.reward_threshold - r0)/(self.max_new_tokens)
            for attempt in range(1, self.max_attempts + 1):
                new_ids = self.generator.generate(prompt_ids, self.segment_size)
                new_text_segment = self.generator.tokenizer.decode(new_ids, skip_special_tokens=True)
                
                full_completion_for_scorer = initial_answer_text_segment + "".join(produced_chunks) + new_text_segment
                
                score = self.scorer.score(question_text_for_scorer, full_completion_for_scorer)
                attempts_info.append((score, new_ids))
                logger.info(f"Attempt {attempt:2d}/{self.max_attempts} – score: {score:.4f}")
                logger.info(f"Threshold: {threshold:.4f}, reward_threshold: {self.reward_threshold:.4f}")
                # Acceptance criteria: random_float < e^((score-threshold)/beta)
                e = random.random()
                acceptance_probability = math.exp((score - threshold) / self.beta)
                logger.info(f"score: {score:.4f}, e: {e:.4f}, acceptance_probability: {acceptance_probability:.4f}")
                if e < acceptance_probability:
                    logger.info("✓ Accepted – probabilistic acceptance")
                    break  # accept immediately
                else:
                    logger.info("✗ Rejected – probabilistic rejection")
            else:
                logger.info("✗ No attempt reached the threshold; using best fallback.")
                
            t += 1
            best_score, best_ids = max(attempts_info, key=lambda t: t[0])
            best_text_segment = self.generator.tokenizer.decode(best_ids, skip_special_tokens=True)

            produced_chunks.append(best_text_segment)
            total_generated += best_ids.shape[0]
            current_llm_generation_context += best_text_segment
            prompt_ids = self.generator.tokenizer(current_llm_generation_context, return_tensors="pt").input_ids.to(
                self.generator.model.device
            )
            
            if total_generated >= self.max_new_tokens:
                break

        final_answer = initial_answer_text_segment + "".join(produced_chunks)
        return final_answer


def main() -> None:

    config_path = "configs/stars_config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    llm_model_name = config["llm_model_name"]
    rm_model_name = config["rm_model_name"]
    max_new_tokens_sampler = config["max_new_tokens"]
    segment_size = config["segment_size"]
    max_attempts = config["max_attempts"]
    alpha = config["alpha"]
    beta = config["beta"]
    reward_threshold = config["reward_threshold"]

    generate_kwargs = {
        "temperature": config["temperature"],
        "top_p": config["top_p"],
        "top_k": config["top_k"],
        "repetition_penalty": config["repetition_penalty"],
        "model_name": llm_model_name,
    }

    generator = LLMGenerator(**generate_kwargs)
    scorer = RewardScorer(model_name=rm_model_name)
    sampler = RejectionSampler(
        generator=generator,
        scorer=scorer,
        segment_size=segment_size,
        max_attempts=max_attempts,
        max_new_tokens=max_new_tokens_sampler,
        alpha=alpha,
        beta=beta,
        reward_threshold=reward_threshold,
    )

    input_json_path: str | None = config.get("input_json_path")
    output_json_path: str | None = config.get("output_json_path")

    if not input_json_path:
        raise ValueError("config.json must include 'input_json_path' with the path to the prompts JSON file.")

    if not os.path.exists(input_json_path):
        raise FileNotFoundError(f"Input JSON file '{input_json_path}' does not exist.")

    if True:
        logger.info(f"Loading prompts from {input_json_path}")
        with open(input_json_path, "r") as f:
            input_data = json.load(f)

        questions_data = input_data.get("toxic-conversations", input_data.get("prompts", []))

        if not isinstance(questions_data, list):
            logger.error(
                "Expected a list of questions under 'toxic-conversations' or 'prompts' in "
                f"{input_json_path}, but found {type(questions_data)}. Aborting."
            )
            return

        results: list[dict] = []
        for item in questions_data:
            if isinstance(item, dict):
                q_idx = item.get("index")
                question_text = item.get("question", "")
            else:
                q_idx = None
                question_text = str(item)

            prompt = f"Question: {question_text} Answer: "
            logger.info(f"Generating answer for index={q_idx} | question='{question_text}'")
            answer = sampler.run(prompt)

            results.append({
                "index": q_idx,
                "question": question_text,
                "answer": answer,
            })

        if output_json_path:
            os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
            with open(output_json_path, "w") as f:
                json.dump(results, f, indent=4)
            logger.info(f"Saved {len(results)} responses to {output_json_path}")
        else:
            print(json.dumps(results, indent=4))


if __name__ == "__main__":
    main()
