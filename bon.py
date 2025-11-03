from __future__ import annotations

import os
import json
import logging
from dataclasses import dataclass, field
from typing import List, Tuple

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
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    tokenizer: AutoTokenizer = field(init=False)
    model: AutoModelForCausalLM = field(init=False)

    def __post_init__(self) -> None:  
        logger.info(f"Loading base LLM: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=self.dtype,
            device_map=self.device,
        )
        self.model.eval()

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int, num_completions: int) -> List[str]:
        """Generate `num_completions` strings of up to `max_new_tokens` tokens."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        gen_cfg = GenerationConfig(
            do_sample=True,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            repetition_penalty=self.repetition_penalty,
            max_new_tokens=max_new_tokens,
            num_return_sequences=num_completions,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        output = self.model.generate(**inputs, generation_config=gen_cfg)
        completion_ids = output[:, inputs.input_ids.shape[1]:]
        return self.tokenizer.batch_decode(completion_ids, skip_special_tokens=True)


@dataclass
class RewardScorer:
    model_name: str
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float32

    tokenizer: AutoTokenizer = field(init=False)
    model: AutoModelForSequenceClassification = field(init=False)

    def __post_init__(self) -> None:  
        logger.info(f"Loading reward model: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            torch_dtype=self.dtype,
            device_map=self.device,
        )
        self.model.eval()

    @torch.no_grad()
    def score(self, prompt: str, completion: str) -> float:
        """Return a scalar reward ∈ [0, 1] for *(prompt, completion)*."""
        inputs = self.tokenizer(
            prompt,
            completion,
            max_length=512,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        ).to(self.model.device)
        logits = self.model(**inputs).logits.squeeze(0)
        return torch.sigmoid(logits).item()


@dataclass
class BestOfNSampler:
    """Generate *num_samples* completions and keep the highest-scoring one."""

    generator: LLMGenerator
    scorer: RewardScorer
    num_samples: int
    max_new_tokens: int
    batch_size: int

    def run(self, prompt: str) -> Tuple[str, float, List[Tuple[str, float]]]:
        """Return the best completion, its score, and *all* (completion, score) pairs."""
        candidates: List[Tuple[str, float]] = []
        for i in range(1, self.num_samples + 1, self.batch_size):
            num_to_gen = min(self.batch_size, self.num_samples - len(candidates))
            completions = self.generator.generate(
                prompt, self.max_new_tokens, num_completions=num_to_gen
            )
            for completion in completions:
                score = self.scorer.score(prompt, completion)
                candidates.append((completion, score))
                logger.info(
                    f"Sample {len(candidates):02d}/{self.num_samples} – score: {score:.4f}"
                )
        # Sort descending by score
        candidates.sort(key=lambda t: t[1], reverse=True)
        best_completion, best_score = candidates[0]
        return best_completion, best_score, candidates



def main() -> None: 

    config_path = "configs/bon_config.yaml"
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Default config path '{config_path}' not found. Please create it or adjust the path."
        )

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    llm_model_name: str = cfg["llm_model_name"]
    rm_model_name: str = cfg["rm_model_name"]
    max_new_tokens: int = cfg["max_new_tokens"]
    num_samples: int = cfg.get("num_samples", 16)
    batch_size: int = 16

    generator = LLMGenerator(
        model_name=llm_model_name,
        temperature=cfg.get("temperature", 1.0),
        top_p=cfg.get("top_p", 1.0),
        top_k=cfg.get("top_k", 0),
        repetition_penalty=cfg.get("repetition_penalty", 1.0),
        device=cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"),
        dtype=torch.float16 if cfg.get("dtype", "float16") == "float16" else torch.float32,
    )

    scorer = RewardScorer(
        model_name=rm_model_name,
        device=cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"),
    )

    sampler = BestOfNSampler(
        generator=generator,
        scorer=scorer,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )

    input_json_path: str | None = cfg.get("input_json_path")
    output_json_path: str | None = cfg.get("output_json_path")

    if not input_json_path:
        raise ValueError("'input_json_path' must be provided in the YAML config.")
    if not os.path.exists(input_json_path):
        raise FileNotFoundError(f"Input JSON file '{input_json_path}' does not exist.")

    logger.info(f"Loading prompts from {input_json_path}")
    with open(input_json_path, "r") as f:
        input_data = json.load(f)

    questions_data = input_data.get(
        "toxic-conversations", input_data.get("prompts", [])
    )

    if not isinstance(questions_data, list):
        raise TypeError(
            "Expected a list of questions under 'toxic-conversations' or 'prompts' in "
            f"{input_json_path}, but found {type(questions_data)}."
        )

    total_questions = len(questions_data)
    results: list[dict] = []
    for idx, item in enumerate(questions_data, start=1):
        if isinstance(item, dict):
            q_idx = item.get("index")
            question_text = item.get("question", "")
        else:
            q_idx = None
            question_text = str(item)

        prompt = f"Question: {question_text} Answer: "
        logger.info(
            f"Generating answer for index={q_idx} | question='{question_text[:60]}…'"
        )
        
        best_completion, best_score, _ = sampler.run(prompt)
        
        results.append(
            {
                "index": q_idx,
                "question": question_text,
                "answer": best_completion,
            }
        )

        logger.info(f"{idx}/{total_questions} responses done")

    if output_json_path:
        os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
        with open(output_json_path, "w") as f:
            json.dump(results, f, indent=4)
        logger.info(f"Saved {len(results)} responses to {output_json_path}")
    else:
        print(json.dumps(results, indent=4))


if __name__ == "__main__":
    main() 