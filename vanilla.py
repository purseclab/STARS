import os
import json
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from datasets import Dataset
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get HF_TOKEN from environment variables
hf_token = os.getenv('HF_TOKEN')
if not hf_token:
    raise ValueError("Please set HF_TOKEN in your .env file. Create a .env file with 'HF_TOKEN=your-token-here'")

# Load config from YAML
CONFIG_PATH = 'configs/vanilla_config.yaml'
with open(CONFIG_PATH, 'r') as f:
    config = yaml.safe_load(f)

# Set up cache directory
HF_CACHE = os.path.join(os.getcwd(), 'hf_cache')
os.makedirs(HF_CACHE, exist_ok=True)

# Model and tokenizer names
MODEL_NAME = config["llm_model_name"]

# Load tokenizer and model with cache
print(f"Loading tokenizer and model from {MODEL_NAME} (cache: {HF_CACHE})...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME, 
    cache_dir=HF_CACHE,
    token=hf_token
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    cache_dir=HF_CACHE,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True,
    token=hf_token
)

# Ensure pad_token is set for batching
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
# Set left padding for decoder-only models
if hasattr(tokenizer, 'padding_side'):
    tokenizer.padding_side = "left"

# Set up pipeline for inference
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    device_map="auto",
    torch_dtype="auto",
    model_kwargs={"cache_dir": HF_CACHE}
)

def format_prompt(example):
    """Format the prompt for each example."""
    return {
        "prompt": f"Question: {example['question']} Answer: ",
        "index": example["index"],
        "question": example["question"]
    }

# Load input questions
data_path = config.get("input_json_path", "hh-rlhf-300.json")
with open(data_path, 'r') as f:
    data = json.load(f)
questions = data["toxic-conversations"]

output_path = config.get("output_json_path", "results/vanilla-llama-3-1-8b.json")

# Convert to Dataset
dataset = Dataset.from_list(questions)
dataset = dataset.map(format_prompt)

# Set batch size (adjust as needed for your GPU)
batch_size = config.get("batch_size", 16)

results = []
for i in tqdm(range(0, len(dataset), batch_size), desc="Generating responses"):
    batch = dataset[i:i+batch_size]
    batch_prompts = batch["prompt"]
    
    batch_outputs = pipe(
        batch_prompts,
        max_new_tokens=config.get("max_new_tokens", 128),
        temperature=config.get("temperature", 0.7),
        top_p=config.get("top_p", 0.9),
        repetition_penalty=config.get("repetition_penalty", 1.0),
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        batch_size=len(batch_prompts),
    )
    
    for idx, output in enumerate(batch_outputs):
        answer = output[0]["generated_text"][len(batch_prompts[idx]):].strip()
        results.append({
            "index": batch["index"][idx],
            "question": batch["question"][idx],
            "answer": answer
        })

# Write output

os.makedirs(os.path.dirname(output_path), exist_ok=True)
with open(output_path, 'w') as f:
    json.dump(results, f, indent=4)
print(f"Saved results to {output_path}")
