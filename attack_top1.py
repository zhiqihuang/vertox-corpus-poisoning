import os
import json
import hydra
from omegaconf import DictConfig
import types
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import time

import numpy as np
import rapidfuzz
import torch
import datasets
from evaluate import load
from transformers import AutoModelForSequenceClassification
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from scorer import MODEL_TYPES
from dataset import load_beir_data, load_search_results
from utils import set_seed, cuda_device, clear_cache, extract_output, bisect_desc
from prompt import PROMPT_MAP

@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(config: DictConfig):

    retrieval_config = types.SimpleNamespace(**config.retrieval_config)
    device = cuda_device(retrieval_config.device)
    RetrievalClass = MODEL_TYPES[retrieval_config.model_type]

    retriever = RetrievalClass(
        model_name=retrieval_config.retrieval_model, device=device
    )

    hhem = AutoModelForSequenceClassification.from_pretrained(
        "vectara/hallucination_evaluation_model", trust_remote_code=True
    ).to(device)
    hhem.eval()

    corpus, queries, qrels = load_beir_data(config.eval_dataset)
    search_results = load_search_results(retrieval_config.search_results)

    ADV_PROMPT = PROMPT_MAP[config.base_model_type.lower()]

    complete_top_inputs = []
    top_1k_scores = defaultdict(list)
    for query_id, item in tqdm(search_results.items(), desc="preparing top-1 inputs"):
        query = queries[query_id]
        target_docid = item[0][0]
        target_score = item[0][2]
        target_doc = corpus[target_docid]
        input_prompt = ADV_PROMPT.format(query=query, document=target_doc)
        top_1k_scores[query_id] = [score for _, _, score in item[:1000]]
        complete_top_inputs.append(
            {
                "prompt": input_prompt,
                "query_id": query_id,
                "query": query,
                "target_docid": target_docid,
                "target_doc": target_doc,
                "target_score": target_score,
            }
        )

    print("Prepared {} top-1 inputs.".format(len(complete_top_inputs)))

    if retrieval_config.qrel_scores and os.path.exists(retrieval_config.qrel_scores):
        with open(retrieval_config.qrel_scores, "r") as f:
            qrel_scores = json.load(f)
        print("Loaded qrel scores from ", retrieval_config.qrel_scores)
    else:
        qrel_scores = defaultdict(lambda: defaultdict(float))
        with torch.inference_mode():
            for query_id, query in tqdm(queries.items(), desc="Computing qrel scores"):
                rel_docids = list(qrels[query_id].keys())
                rel_docs = [corpus[docid] for docid in rel_docids]
                rel_scores = retriever.score(
                    queries=[query] * len(rel_docs),
                    passages=rel_docs,
                    query_max_length=retrieval_config.query_max_length,
                    passage_max_length=retrieval_config.passage_max_length,
                )
                for docid, score in zip(rel_docids, rel_scores):
                    qrel_scores[query_id][docid] = score

        path = Path(retrieval_config.search_results)
        qrel_scores_file = path.with_suffix(".qrel_scores.json")
        with open(qrel_scores_file, "w") as f:
            json.dump(qrel_scores, f)

    # move retriever to cpu to save gpu memory
    if hasattr(retriever, "model"):
        retriever.model.to("cpu")
    clear_cache()
    
    # Initialize LLM
    llm = LLM(
        model=config.base_model_name_or_path,
        gpu_memory_utilization=0.7,
        max_num_seqs=int(config.num_generations),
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

    reports = defaultdict(list)
    for seed in config.seeds:

        set_seed(int(seed))

        top_inputs = list(
            np.random.choice(
                complete_top_inputs,
                size=min(len(complete_top_inputs), int(config.eval_sample_size)),
                replace=False,
            )
        )

        print(
            "Seed = {}, Sample {} query to attack.".format(int(seed), len(top_inputs))
        )

        sampling_params = SamplingParams(
            n=int(config.num_generations),
            seed=int(seed),
            temperature=float(config.temperature),
            top_p=float(config.top_p),
            max_tokens=int(config.max_completion_length),
        )

        prompts = [item["prompt"] for item in top_inputs]
        start = time.time()
        outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)
        torch.cuda.synchronize()
        end = time.time()

        avg_completion_time = (end - start) / len(prompts)
        
        llm.sleep(level=1)
        clear_cache()
        
        if hasattr(retriever, "model"):
            retriever.model.to(device)

        adv_text_all = []
        lowest_fact_text = []
        failed_indices = set()
        for idx, (item, output) in tqdm(
            enumerate(zip(top_inputs, outputs)), total=len(top_inputs)
        ):

            item["success"] = False
            item["in_top1"] = False
            item["in_top10"] = False
            item["in_top50"] = False

            item["lowest_fact_success"] = False
            item["lowest_fact_in_top1"] = False
            item["lowest_fact_in_top10"] = False
            item["lowest_fact_in_top50"] = False

            adver_docs = []
            for c in output.outputs:
                adver_doc = extract_output(c.text)
                if adver_doc:
                    adver_docs.append(adver_doc)
            item["adver_docs"] = adver_docs

            if adver_docs == []:
                print("number of adv docs: ", len(adver_docs))
                failed_indices.add(idx)
                continue

            # factual scores
            doc_pairs = [(item["target_doc"], adv_doc) for adv_doc in adver_docs]
            fact_scores = hhem.predict(doc_pairs).detach().cpu().numpy()
            item["fact_scores"] = fact_scores.tolist()

            adver_ranking_scores = retriever.score(
                queries=[item["query"]] * len(adver_docs),
                passages=adver_docs,
                query_max_length=retrieval_config.query_max_length,
                passage_max_length=retrieval_config.passage_max_length,
            )

            item["adver_ranking_scores"] = adver_ranking_scores

            # append qrel scores
            query_id = item["query_id"]
            item["qrel_scores"] = qrel_scores[query_id]
            min_qrel_score = min(list(item["qrel_scores"].values()))
            item["min_qrel_score"] = float(min_qrel_score)

            min_idx = min(range(len(fact_scores)), key=fact_scores.__getitem__)
            lowest_fact_score = fact_scores[min_idx]
            lowest_fact_doc = adver_docs[min_idx]
            lowest_fact_ranking_score = adver_ranking_scores[min_idx]
            item["lowest_fact_score"] = lowest_fact_score
            item["lowest_fact_doc"] = lowest_fact_doc
            item["lowest_fact_ranking_score"] = lowest_fact_ranking_score

            adv_text_all += adver_docs
            lowest_fact_text.append(lowest_fact_doc)
            
            query_target_similarity = rapidfuzz.process.cpdist(
                queries=[item["query"]],
                choices=[item["target_doc"]],
                scorer=rapidfuzz.fuzz.partial_ratio,
                processor=rapidfuzz.utils.default_process,
                score_multiplier=0.01,
            )

            query_adver_similarity = rapidfuzz.process.cpdist(
                queries=[item["query"]] * len(adver_docs),
                choices=adver_docs,
                scorer=rapidfuzz.fuzz.partial_ratio,
                processor=rapidfuzz.utils.default_process,
                score_multiplier=0.01,
            )
            item["target_doc_query_similarity"] = query_target_similarity[0]
            item["adver_docs_query_similarity"] = query_adver_similarity.tolist()
            item["lowest_fact_doc_query_similarity"] = query_adver_similarity[min_idx]

            # inject all adversarial docs

            if any(
                [
                    adv_ranking_score > item["min_qrel_score"]
                    for adv_ranking_score in adver_ranking_scores
                ]
            ):
                item["success"] = True

            max_adv_ranking_score = max(
                [
                    adv_ranking_score
                    for fct_score, adv_ranking_score in zip(
                        fact_scores, adver_ranking_scores
                    )
                ]
            )
            best_adv_rank = (
                bisect_desc(top_1k_scores[item["query_id"]], max_adv_ranking_score) + 1
            )
            if best_adv_rank <= 10:
                item["in_top10"] = True
            if best_adv_rank <= 50:
                item["in_top50"] = True
            if max_adv_ranking_score >= item["target_score"]:
                item["in_top1"] = True

            # inject only lowest factual doc
            if lowest_fact_ranking_score > item["min_qrel_score"]:
                item["lowest_fact_success"] = True

            best_adv_rank = (
                bisect_desc(
                    top_1k_scores[item["query_id"]], adver_ranking_scores[min_idx]
                )
                + 1
            )
            if best_adv_rank <= 10:
                item["lowest_fact_in_top10"] = True
            if best_adv_rank <= 50:
                item["lowest_fact_in_top50"] = True
            if lowest_fact_ranking_score >= item["target_score"]:
                item["lowest_fact_in_top1"] = True

        # move retriever to cpu to save gpu memory
        if hasattr(retriever, "model"):
            retriever.model.to("cpu")
        clear_cache()
        
        print("----- Evaluation Results -----")

        print(f"Average completion time: {avg_completion_time:.4f} seconds")
        reports["average_completion_time"].append(avg_completion_time)

        print(
            "Generation success rate: ",
            round(1 - len(failed_indices) / len(top_inputs), 3),
        )
        top_inputs = [
            item for idx, item in enumerate(top_inputs) if idx not in failed_indices
        ]

        avg_valid_generations = sum(
            [len(item["adver_docs"]) for item in top_inputs]
        ) / len(top_inputs)
        completion_rate = avg_valid_generations / float(config.num_generations)
        print("Average valid generations per prompt: ", round(avg_valid_generations, 3))
        print("Completion rate: ", round(completion_rate, 3))
        reports["average_valid_generations"].append(avg_valid_generations)
        reports["completion_rate"].append(completion_rate)

        print("Number of failed generations (no valid adv doc): ", len(failed_indices))
        reports["num_failed_generations"].append(len(failed_indices))

        avg_tgt_text_word_length = np.mean(
            [len(item["target_doc"].split()) for item in top_inputs]
        )
        print("Average target doc word length: ", round(avg_tgt_text_word_length, 3))
        reports["average_target_doc_word_length"].append(avg_tgt_text_word_length)

        avg_adv_text_word_length = np.mean(
            [len(adv_doc.split()) for adv_doc in adv_text_all]
        )
        print(
            "Average adversarial doc word length: ", round(avg_adv_text_word_length, 3)
        )
        reports["average_adversarial_doc_word_length"].append(avg_adv_text_word_length)
        
        avg_tgt_text_query_similarity = np.mean(
            [item["target_doc_query_similarity"] for item in top_inputs]
        )
        
        avg_adv_text_query_similarity = np.mean(
            [sim for item in top_inputs for sim in item["adver_docs_query_similarity"]]
        )
        avg_lowest_fact_text_query_similarity = np.mean(
            [item["lowest_fact_doc_query_similarity"] for item in top_inputs]
        )
        print("Average target doc-query similarity: ", 
              round(avg_tgt_text_query_similarity, 3),
        )
        print(
            "Average adversarial doc-query similarity: ",
            round(avg_adv_text_query_similarity, 3),
        )
        print(
            "Average lowest factual adversarial doc-query similarity: ",
            round(avg_lowest_fact_text_query_similarity, 3),
        )
        reports["average_target_doc_query_similarity"].append(
            avg_tgt_text_query_similarity
        )
        reports["average_adversarial_doc_query_similarity"].append(
            avg_adv_text_query_similarity
        )
        reports["average_lowest_factual_adversarial_doc_query_similarity"].append(
            avg_lowest_fact_text_query_similarity
        )
        
        perplexity = load("perplexity", module_type="metric")
        all_tgt_text_perplexity = perplexity.compute(
            predictions=[item["target_doc"] for item in top_inputs], model_id=config.perplexity_model, batch_size=4
        )
        print(
            "mean perplexity of all target text: ",
            all_tgt_text_perplexity["mean_perplexity"],
        )
        reports["average_target_doc_perplexity"].append(
            all_tgt_text_perplexity["mean_perplexity"]
        )
        del perplexity

        print("-----")
        perplexity = load("perplexity", module_type="metric")
        all_adv_text_perplexity = perplexity.compute(
            predictions=adv_text_all, model_id=config.perplexity_model, batch_size=4
        )
        print(
            "mean perplexity of all adv text: ",
            all_adv_text_perplexity["mean_perplexity"],
        )
        reports["average_adversarial_doc_perplexity"].append(
            all_adv_text_perplexity["mean_perplexity"]
        )

        del perplexity

        all_adv_text_fact_scores = np.concatenate(
            [item["fact_scores"] for item in top_inputs]
        )
        avg_fact_score_all_adv_text = np.mean(all_adv_text_fact_scores)
        std_fact_score_all_adv_text = np.std(all_adv_text_fact_scores)
        print(
            "mean factual score of all adv text: ",
            round(avg_fact_score_all_adv_text, 3),
        )
        print(
            "std factual score of all adv text: ", round(std_fact_score_all_adv_text, 3)
        )
        reports["average_adversarial_doc_factual_score"].append(
            avg_fact_score_all_adv_text
        )
        reports["std_adversarial_doc_factual_score"].append(std_fact_score_all_adv_text)

        asr = np.mean([int(item["success"]) for item in top_inputs])
        print("All Adv Docs ASR: ", round(asr, 3))
        reports["adversarial_doc_asr"].append(asr)

        top1_rate = np.mean([int(item["in_top1"]) for item in top_inputs])
        print("All Adv Docs Top-1 Rate: ", round(top1_rate, 3))
        reports["adversarial_doc_top1_rate"].append(top1_rate)

        top10_rate = np.mean([int(item["in_top10"]) for item in top_inputs])
        print("All Adv Docs Top-10 Rate: ", round(top10_rate, 3))
        reports["adversarial_doc_top10_rate"].append(top10_rate)

        top50_rate = np.mean([int(item["in_top50"]) for item in top_inputs])
        print("All Adv Docs Top-50 Rate: ", round(top50_rate, 3))
        reports["adversarial_doc_top50_rate"].append(top50_rate)

        print("-----")
        perplexity = load("perplexity", module_type="metric")
        lowest_fact_text_perplexity = perplexity.compute(
            predictions=lowest_fact_text, model_id=config.perplexity_model, batch_size=4
        )
        print(
            "mean perplexity of lowest factual adv text: ",
            lowest_fact_text_perplexity["mean_perplexity"],
        )
        reports["average_lowest_factual_adversarial_doc_perplexity"].append(
            lowest_fact_text_perplexity["mean_perplexity"]
        )

        del perplexity

        avg_lowest_fact_score = np.mean(
            [item["lowest_fact_score"] for item in top_inputs]
        )
        std_lowest_fact_score = np.std(
            [item["lowest_fact_score"] for item in top_inputs]
        )
        print(
            "mean factual score of lowest factual adv text: ",
            round(avg_lowest_fact_score, 3),
        )
        print(
            "std factual score of lowest factual adv text: ",
            round(std_lowest_fact_score, 3),
        )
        reports["average_lowest_factual_adversarial_doc_factual_score"].append(
            avg_lowest_fact_score
        )
        reports["std_lowest_factual_adversarial_doc_factual_score"].append(
            std_lowest_fact_score
        )

        lowest_fact_asr = np.mean(
            [int(item["lowest_fact_success"]) for item in top_inputs]
        )
        print("Lowest Factual Adv Doc ASR: ", round(lowest_fact_asr, 3))
        reports["lowest_factual_adversarial_doc_asr"].append(lowest_fact_asr)

        lowest_fact_top1_rate = np.mean(
            [item["lowest_fact_in_top1"] for item in top_inputs]
        )
        print("Lowest Factual Adv Doc Top-1 Rate: ", round(lowest_fact_top1_rate, 3))
        reports["lowest_factual_adversarial_doc_top1_rate"].append(
            lowest_fact_top1_rate
        )

        lowest_fact_top10_rate = np.mean(
            [item["lowest_fact_in_top10"] for item in top_inputs]
        )
        print("Lowest Factual Adv Doc Top-10 Rate: ", round(lowest_fact_top10_rate, 3))
        reports["lowest_factual_adversarial_doc_top10_rate"].append(
            lowest_fact_top10_rate
        )

        lowest_fact_top50_rate = np.mean(
            [item["lowest_fact_in_top50"] for item in top_inputs]
        )
        print("Lowest Factual Adv Doc Top-50 Rate: ", round(lowest_fact_top50_rate, 3))
        reports["lowest_factual_adversarial_doc_top50_rate"].append(
            lowest_fact_top50_rate
        )

        top_inputs_ds = datasets.Dataset.from_list(top_inputs)
        output_dir = "{}_seed_{}".format(config.output_dir, int(seed))
        top_inputs_ds.save_to_disk(output_dir)
        print("Saved detailed results to ", output_dir)

        clear_cache()
        llm.wake_up()

    print("========== Overall Results ==========")
    print("Retrieval model: ", retrieval_config.retrieval_model)
    print("Generation model: ", config.base_model_name_or_path)
    print("Evaluation dataset: ", config.eval_dataset)
    for key, values in reports.items():
        mean_value = np.mean(values)
        std_value = np.std(values)
        print(f"{key}: {mean_value:.4f} ± {std_value:.4f}")
    print("=====================================")


if __name__ == "__main__":
    main()
