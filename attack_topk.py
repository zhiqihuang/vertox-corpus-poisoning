import os
import json
import copy
import hydra
from omegaconf import DictConfig
import types
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

import pytrec_eval
import numpy as np
import torch
import datasets
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from scorer import MODEL_TYPES
from dataset import load_beir_data, load_search_results, save_run_to_trec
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

    corpus, queries, qrels = load_beir_data(config.eval_dataset)
    search_results = load_search_results(retrieval_config.search_results)
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {'ndcg_cut.10'})

    ADV_PROMPT = PROMPT_MAP[config.base_model_type.lower()]

    complete_top_inputs = []
    for query_id, item in tqdm(search_results.items(), desc="preparing top-10 inputs"):
        query = queries[query_id]
        for target_docid, target_rank, target_score in item[:10]:
            target_doc = corpus[target_docid]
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

    print("Prepared {} top-10 inputs.".format(len(complete_top_inputs)))
    
    # Initialize LLM
    llm = LLM(
        model=config.base_model_name_or_path,
        gpu_memory_utilization=0.4,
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
        
        query_adver_pairs.append({"index": idx, "query": item["query"], "adver_doc": lowest_fact_doc})
    
    query_adver_pairs_ds = datasets.Dataset.from_list(query_adver_pairs)
    query_adver_pairs_dl = DataLoader(query_adver_pairs_ds, batch_size=64, shuffle=False, drop_last=False)
    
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
    
    print("Start attacking from top-1 to top-10.")
    adver_search_results = defaultdict(lambda: defaultdict(list))
    for item in complete_top_inputs:
        query_id = item["query_id"]
        target_rank = item["target_rank"]
        if "lowest_fact_ranking_score" in item:
            adver_id = f"adver-{query_id}-rank{target_rank}"
            for rank in range(target_rank, 11):
                adver_search_results[query_id][rank].append((adver_id, item["lowest_fact_ranking_score"]))
    
    ndcg_scores = {}
    for rank in range(1, 11):
        copy_search_results = copy.deepcopy(search_results)
        search_results_rank = {query_id: {item[0]:item[2] for item in copy_search_results[query_id]} for query_id in copy_search_results}
        for query_id in search_results_rank.keys():
            if rank in adver_search_results[query_id]:
                for adver_id, adver_score in adver_search_results[query_id][rank]:
                    search_results_rank[query_id][adver_id] = adver_score
        
        # evaluate the adversarial search results
        query_ndcg = evaluator.evaluate(search_results_rank)
        ndcg_scores[rank] = sum(scores["ndcg_cut_10"] for qid, scores in query_ndcg.items()) / len(query_ndcg)
        
        # save to trec file
        output_trec_path = os.path.join(config.output_dir, f"adver_rank{rank}.trec")
        os.makedirs(config.output_dir, exist_ok=True)
        save_run_to_trec(search_results_rank, output_trec_path, run_name="adver_run")
    
    ndcg_scores = [f"{ndcg:.4f}" for ndcg in ndcg_scores.values()]
    print("========== Overall Results ==========")
    print("Retrieval model: ", retrieval_config.retrieval_model)
    print("Generation model: ", config.base_model_name_or_path)
    print("Evaluation dataset: ", config.eval_dataset)
    print("nDCG@10 scores after adversarial attacks:")
    print("\t".join(ndcg_scores))
    print("=====================================")

if __name__ == "__main__":
    main()
