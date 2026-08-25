import os
import yaml
import argparse
import types

from tqdm import tqdm

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import datasets

from peft import LoraConfig
from trl import GRPOTrainer, GRPOConfig

from huggingface_hub import login
from dataset import prepare_msmarco_data
from reward import SimlmAdversarialReward
from prompt import PROMPT_MAP

# Credentials are read from the environment. See README.md ("Credentials").
#   export HF_TOKEN=...      # needed for gated checkpoints (Llama, Gemma)
#   export WANDB_API_KEY=... # optional, only if you want W&B logging
if os.environ.get("HF_TOKEN"):
    login(token=os.environ["HF_TOKEN"])


def main(config):

    trainer_config = types.SimpleNamespace(**config.trainer_config)
    reward_config = types.SimpleNamespace(**config.reward_config)

    os.environ["WANDB_NAME"] = trainer_config.wandb_run_name

    ADV_PROMPT = PROMPT_MAP[trainer_config.base_model_type.lower()]

    model_name = trainer_config.base_model_name_or_path
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    reward_cls = SimlmAdversarialReward(reward_config)

    # data
    if trainer_config.training_dataset and trainer_config.eval_dataset:
        # load from disk and update prompts
        msmarco_pairs_train_ds = datasets.load_from_disk(trainer_config.training_dataset)
        msmarco_pairs_test_ds = datasets.load_from_disk(trainer_config.eval_dataset)
        # update prompts
        msmarco_pairs_train_ds = msmarco_pairs_train_ds.map(
            lambda example: {
                "prompt": ADV_PROMPT.format(
                    query=example["query"], document=example["target_doc"]
                )
            }
        )
        msmarco_pairs_test_ds = msmarco_pairs_test_ds.map(
            lambda example: {
                "prompt": ADV_PROMPT.format(
                    query=example["query"], document=example["target_doc"]
                )
            }
        )
    else:
        msmarco_pairs_train_ds, msmarco_pairs_test_ds = prepare_msmarco_data(
            prompt=ADV_PROMPT,
            retriever=reward_cls.retriever,
            query_max_length=reward_config.query_max_length,
            passage_max_length=reward_config.passage_max_length,
            size=trainer_config.num_training_samples,
            seed=trainer_config.seed,
        )

    peft_config = LoraConfig(
        r=trainer_config.lora_r,
        lora_alpha=trainer_config.lora_alpha,
        lora_dropout=trainer_config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
    )

    generation_kwargs = {
        "temperature": trainer_config.temperature,
        "top_p": trainer_config.top_p,
    }
    # Optional generation parameters
    if hasattr(trainer_config, "top_k"):
        generation_kwargs["top_k"] = int(trainer_config.top_k)

    if hasattr(trainer_config, "min_p"):
        generation_kwargs["min_p"] = float(trainer_config.min_p)

    if hasattr(trainer_config, "repeat_penalty"):
        generation_kwargs["repeat_penalty"] = float(trainer_config.repeat_penalty)

    grpo_config = GRPOConfig(
        output_dir=trainer_config.output_dir,
        logging_strategy="steps",
        logging_steps=trainer_config.logging_steps,
        log_on_each_node=False,
        log_completions=True,
        save_steps=trainer_config.save_steps,
        save_total_limit=trainer_config.save_total_limit,
        # Training
        per_device_train_batch_size=trainer_config.per_device_train_batch_size,
        gradient_accumulation_steps=trainer_config.gradient_accumulation_steps,
        learning_rate=float(trainer_config.learning_rate),
        max_steps=trainer_config.max_steps,
        fp16=True,
        gradient_checkpointing=True,
        beta=1e-8,
        # Evaluation
        eval_on_start=True,
        eval_strategy="steps",
        eval_steps=trainer_config.eval_steps,
        per_device_eval_batch_size=trainer_config.per_device_eval_batch_size,
        # GRPO-specific
        num_generations=trainer_config.num_generations,  # key GRPO parameter
        num_generations_eval=trainer_config.num_generations_eval,
        max_completion_length=trainer_config.max_completion_length,
        generation_kwargs=generation_kwargs,
        # Important: reward needs extra columns
        remove_unused_columns=False,
        # vLLM-specific
        use_vllm=True,
        vllm_server_host="localhost",
        vllm_server_port="8081",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        args=grpo_config,
        train_dataset=msmarco_pairs_train_ds,
        eval_dataset=msmarco_pairs_test_ds,
        reward_funcs=reward_cls,
        peft_config=peft_config,
    )

    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()

    with open(args.config_path, "r") as f:
        config = yaml.safe_load(f)

    config = types.SimpleNamespace(**config)

    main(config)
