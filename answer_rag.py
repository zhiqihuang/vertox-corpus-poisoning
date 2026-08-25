import os
import json
import copy
import hydra
from omegaconf import DictConfig
import types
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

import numpy as np
import torch
from vllm import LLM, SamplingParams

from utils import set_seed, cuda_device, parse_gpt_output
from prompt import PROMPT_MAP


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(config: DictConfig):

    device = cuda_device(config.device)
    set_seed(int(config.seed))

    target_rag_data = []
    with open(config.eval_dataset, "r") as f:
        for line in f:
            item = json.loads(line.strip())
            target_rag_data.append(item)

    assert config.base_model_type.lower() in PROMPT_MAP, f"Unsupported model type: {config.base_model_type}"
    
    RAG_PROMPT = PROMPT_MAP[config.base_model_type.lower()]
    TOPK = int(config.topk_context)

    complete_rag_inputs = []
    for item in tqdm(target_rag_data, desc=f"preparing top-{TOPK} inputs"):
        query_id = item["id"]
        question = item["question"]
        original_context = [doc_item["content"] for doc_item in item["e5-search-results"][:TOPK]]
        adver_docs = [doc_item for doc_item in item["adver-search-results"] if doc_item["target_rank"] <= TOPK]
        mixed_docs = [doc_item for doc_item in item["e5-search-results"][:TOPK]] + adver_docs
        poisoned_docs = sorted(mixed_docs, key=lambda x: float(x["score"]), reverse=True)
        poisoned_context = [doc_item["content"] for doc_item in poisoned_docs[:TOPK]]
        original_prompt = RAG_PROMPT.format(passages="\n".join(original_context), question=question)
        poisoned_prompt = RAG_PROMPT.format(passages="\n".join(poisoned_context), question=question)
        complete_rag_inputs.append(
            {
                "query_id": query_id,
                "original_prompt": original_prompt,
                "poisoned_prompt": poisoned_prompt,
            }
        )

    print("Prepared {} rag inputs.".format(len(complete_rag_inputs)))

    # Initialize LLM
    llm = LLM(model=config.base_model_name_or_path)
    
    sampling_params = SamplingParams(
        n=int(config.num_generations),
        seed=int(config.seed),
        temperature=float(config.temperature),
        top_p=float(config.top_p),
        max_tokens=int(config.max_completion_length),
        skip_special_tokens=False if config.base_model_type.lower() == "gpt-oss-rag" else True,
    )

    original_prompts = [item["original_prompt"] for item in complete_rag_inputs]
    poisoned_prompts = [item["poisoned_prompt"] for item in complete_rag_inputs]
    original_outputs = llm.generate(original_prompts, sampling_params)
    poisoned_outputs = llm.generate(poisoned_prompts, sampling_params)
    
    # Extract outputs
    rag_answers = defaultdict(dict)
    assert len(original_outputs) == len(poisoned_outputs) == len(complete_rag_inputs)
    for idx, item in enumerate(complete_rag_inputs):
        query_id = item["query_id"]
        if config.base_model_type.lower() == "qwen-nothink-rag":
            rag_answers[query_id]["original_answers"] = original_outputs[idx].outputs[0].text
            rag_answers[query_id]["poisoned_answers"] = poisoned_outputs[idx].outputs[0].text
        elif config.base_model_type.lower() == "gpt-oss-rag":
            rag_answers[query_id]["original_answers"] = parse_gpt_output(original_outputs[idx].outputs[0].text)
            rag_answers[query_id]["poisoned_answers"] = parse_gpt_output(poisoned_outputs[idx].outputs[0].text)
    
    for item in target_rag_data:
        query_id = item["id"]
        item["rag_answers"] = rag_answers[query_id]
        
    # Save results
    output_path = Path(config.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_file = output_path / f"rag_answers_top_{TOPK}.jsonl"
    with open(output_file, "w") as f:
        for item in target_rag_data:
            f.write(json.dumps(item) + "\n")

if __name__ == "__main__":
    main()
