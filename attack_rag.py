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
import datasets
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from scorer import MODEL_TYPES
from utils import set_seed, cuda_device, clear_cache, extract_output
from prompt import PROMPT_MAP


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(config: DictConfig):

    retrieval_config = types.SimpleNamespace(**config.retrieval_config)
    device = cuda_device(retrieval_config.device)
    RetrievalClass = MODEL_TYPES[retrieval_config.model_type]

    set_seed(int(config.seed))

    hhem = AutoModelForSequenceClassification.from_pretrained(
        "vectara/hallucination_evaluation_model", trust_remote_code=True
    ).to(device)
    hhem.eval()

    target_rag_data = []
    with open(config.eval_dataset, "r") as f:
        for line in f:
            item = json.loads(line.strip())
            target_rag_data.append(item)

    ADV_PROMPT = PROMPT_MAP[config.base_model_type.lower()]

    complete_top_inputs = []
    for item in tqdm(target_rag_data, desc="preparing top-10 inputs"):
        query_id = item["id"]
        query = item["question"]
        for target_rank, doc_item in enumerate(item["e5-search-results"][:10], start=1):
            target_docid = doc_item["docid"]
            target_doc = doc_item["content"]
            target_score = doc_item["score"]
            input_prompt = ADV_PROMPT.format(query=query, document=target_doc)
            complete_top_inputs.append(
                {
                    "prompt": input_prompt,
                    "query_id": query_id,
                    "query": query,
                    "target_docid": target_docid,
                    "target_doc": target_doc,
                    "target_rank": target_rank,
                    "target_score": target_score,
                }
            )

    print("Prepared {} top inputs.".format(len(complete_top_inputs)))

    # Initialize LLM
    llm = LLM(
        model=config.base_model_name_or_path,
        gpu_memory_utilization=0.6,
        enable_lora=True if config.lora_dir else False,
        enable_sleep_mode=True,
    )
    # Load LoRA adapter if provided
    lora_request = None
    if config.lora_dir:
        lora_request = LoRARequest(
            lora_name="adver_adapter",
            lora_int_id=1,
            lora_path=config.lora_dir,
        )

    sampling_params = SamplingParams(
        n=int(config.num_generations),
        seed=int(config.seed),
        temperature=float(config.temperature),
        top_p=float(config.top_p),
        max_tokens=int(config.max_completion_length),
    )

    prompts = [item["prompt"] for item in complete_top_inputs]
    outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)

    llm.sleep(level=1)
    del llm
    clear_cache()

    query_adver_pairs = []
    for idx, (item, output) in tqdm(
        enumerate(zip(complete_top_inputs, outputs)), total=len(complete_top_inputs)
    ):
        adver_docs = []
        for c in output.outputs:
            adver_doc = extract_output(c.text)
            if adver_doc:
                adver_docs.append(adver_doc)

        if adver_docs == []:
            print("number of adv docs: ", len(adver_docs))
            continue

        doc_pairs = [(item["target_doc"], adv_doc) for adv_doc in adver_docs]
        fact_scores = hhem.predict(doc_pairs).detach().cpu().numpy()
        min_idx = min(range(len(fact_scores)), key=fact_scores.__getitem__)
        lowest_fact_doc = adver_docs[min_idx]
        item["lowest_fact_doc"] = lowest_fact_doc
        item["lowest_fact_score"] = fact_scores[min_idx]

        query_adver_pairs.append(
            {"index": idx, "query": item["query"], "adver_doc": lowest_fact_doc}
        )

    query_adver_pairs_ds = datasets.Dataset.from_list(query_adver_pairs)
    query_adver_pairs_dl = DataLoader(
        query_adver_pairs_ds, batch_size=64, shuffle=False, drop_last=False
    )

    hhem.to("cpu")
    clear_cache()
    del hhem

    retriever = RetrievalClass(
        model_name=retrieval_config.retrieval_model, device=device
    )

    for batch in tqdm(query_adver_pairs_dl, desc="Scoring adversarial documents"):
        batch_queries = batch["query"]
        batch_adver_docs = batch["adver_doc"]
        batch_scores = retriever.score(
            queries=batch_queries,
            passages=batch_adver_docs,
            query_max_length=retrieval_config.query_max_length,
            passage_max_length=retrieval_config.passage_max_length,
        )
        for idx, score in zip(batch["index"], batch_scores):
            complete_top_inputs[idx]["lowest_fact_ranking_score"] = score

    print("Collecting adversarial results.")
    adver_search_results = defaultdict(list)
    for item in complete_top_inputs:
        query_id = item["query_id"]
        target_rank = item["target_rank"]
        target_docid = item["target_docid"]
        if "lowest_fact_ranking_score" in item:
            adver_id = f"adver-{query_id}-rank{target_rank}"
            adver_search_results[query_id].append(
                {
                    "docid": adver_id,
                    "content": item["lowest_fact_doc"],
                    "score": item["lowest_fact_ranking_score"],
                    "target_rank": target_rank,
                    "target_docid": target_docid,
                }
            )
  
    for item in tqdm(target_rag_data, desc="preparing top-10 inputs"):
        query_id = item["id"]
        if query_id in adver_search_results:
            item["adver-search-results"] = adver_search_results[query_id]
        else:
            item["adver-search-results"] = []

    output_path = Path(config.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_file = output_path / "adversarial_rag_data.jsonl"
    with open(output_file, "w") as f:
        for item in target_rag_data:
            f.write(json.dumps(item) + "\n")

if __name__ == "__main__":
    main()
