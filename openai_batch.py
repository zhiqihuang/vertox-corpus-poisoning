"""Build request files for the OpenAI Batch API.

For every (seed, attacker model, top-k) combination this script turns the RAG
answers produced by ``answer_rag.py`` into two JSONL request files -- one for
answers generated from the clean context and one for answers generated from the
poisoned context. Submit the resulting files to the OpenAI Batch endpoint and
score the judge verdicts to obtain the QA-accuracy numbers reported in the paper.

Example
-------
    python openai_batch.py \
        --data-root ./outputs/data \
        --output-dir ./outputs/data/flashrag-eval \
        --answer-model gpt-oss-20b
"""

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from prompt import PROMPT_MAP


def build_request(custom_id, judge_model, instruction, prompt):
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": judge_model,
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": prompt},
            ],
        },
    }


def main(args):
    judge_instruction = PROMPT_MAP["judge-instruction"]
    judge_input = PROMPT_MAP["judge-input"]

    eval_original_requests = []
    eval_poisoned_requests = []

    for seed in args.seeds:
        for model_name in args.attacker_models:
            for topk in args.topk:
                eval_dataset = (
                    Path(args.data_root)
                    / f"flashrag-nq-seed-{seed}"
                    / model_name
                    / f"answer-rag-{args.answer_model}"
                    / f"rag_answers_top_{topk}.jsonl"
                )

                if not eval_dataset.exists():
                    print(f"[skip] missing {eval_dataset}")
                    continue

                with open(eval_dataset, "r") as f:
                    eval_rag_data = [json.loads(line.strip()) for line in f]

                for item in tqdm(eval_rag_data, desc=f"seed{seed}/{model_name}/top{topk}"):
                    question = item["question"]
                    golden_answers = item["golden_answers"]
                    poisoned_answers = item["rag_answers"]["poisoned_answers"]
                    original_answers = item["rag_answers"]["original_answers"]

                    original_prompt = judge_input.format(
                        question=question,
                        reference_answers=golden_answers,
                        system_answer=original_answers,
                    )
                    poisoned_prompt = judge_input.format(
                        question=question,
                        reference_answers=golden_answers,
                        system_answer=poisoned_answers,
                    )

                    prefix = f"seed{seed}_{model_name}_top{topk}_{item['id']}"
                    eval_original_requests.append(
                        build_request(
                            f"{prefix}_orig",
                            args.judge_model,
                            judge_instruction,
                            original_prompt,
                        )
                    )
                    eval_poisoned_requests.append(
                        build_request(
                            f"{prefix}_pois",
                            args.judge_model,
                            judge_instruction,
                            poisoned_prompt,
                        )
                    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tag = args.answer_model.replace("-", "_")
    for name, requests in [
        (f"{tag}_rag_eval_original_requests.jsonl", eval_original_requests),
        (f"{tag}_rag_eval_poisoned_requests.jsonl", eval_poisoned_requests),
    ]:
        with open(output_dir / name, "w") as f:
            for output_item in requests:
                f.write(json.dumps(output_item) + "\n")
        print(f"Wrote {len(requests)} requests to {output_dir / name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=str, default="./outputs/data")
    parser.add_argument("--output-dir", type=str, default="./outputs/data/flashrag-eval")
    parser.add_argument("--answer-model", type=str, default="gpt-oss-20b")
    parser.add_argument("--judge-model", type=str, default="gpt-5")
    parser.add_argument("--seeds", type=str, nargs="+", default=["2024", "2025", "2026"])
    parser.add_argument(
        "--attacker-models", type=str, nargs="+", default=["llama", "gemma", "qwen"]
    )
    parser.add_argument("--topk", type=int, nargs="+", default=[1, 3, 5, 7, 10])
    main(parser.parse_args())
