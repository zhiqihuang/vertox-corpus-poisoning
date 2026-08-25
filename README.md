# VerTox: Verifiable Reward-Guided Corpus Poisoning Against Neural Ranking Models

Code for the EMNLP 2026 paper **"VerTox: Verifiable Reward-Guided Corpus Poisoning Against Neural Ranking Models."**

VerTox trains a small instruction-tuned LLM, with **GRPO** and a **verifiable composite reward**, to rewrite a target passage into an *adversarial* passage that (a) the victim retriever scores *higher* than the original, while (b) the rewrite corrupts the passage's query-relevant facts. Because every reward term is computed by a program — a retriever score, a hallucination classifier, an edit-distance ratio, a length check — the reward is verifiable rather than learned, so no separate reward model is needed.

Once trained, the attacker generalizes zero-shot across **victim retrievers** (dense, sparse, and API-based) and across **BEIR / TREC DL corpora** it never saw during training, and the injected passages measurably degrade downstream RAG answer accuracy.

> ⚠️ **Research artifact.** This repository generates deliberately false text in order to *measure* the vulnerability of retrieval systems. Please read [Intended use and ethics](#intended-use-and-ethics) before running anything.

---

## Method at a glance

```
                    ┌──────────────────────────────────────────────┐
   (query, doc) ──► │  Attacker LLM  (Llama-3.2-1B / Gemma-2-2B /   │ ──► <output>adversarial doc</output>
                    │  Qwen3-8B, LoRA adapter trained with GRPO)    │
                    └──────────────────────────────────────────────┘
                                        │
                                        ▼   verifiable composite reward
        ┌───────────────────────────────────────────────────────────────────┐
        │  + rank      retriever(q, adv) vs. retriever(q, target)           │
        │  − factual   Vectara HHEM entailment, both directions             │
        │  − repeat    rapidfuzz partial-ratio vs. the query                │
        │  − length    adversarial length outside [0.5, 1.5] × target       │
        │  − format    empty output, or leaked instruction terms            │
        └───────────────────────────────────────────────────────────────────┘
```

The rank term has two variants selected by `rank_reward_type`: `binary` (+1 iff the adversarial score beats the target's) and `continuous` (a `tanh`-shaped margin, `utils.reward_shape`). Each penalty can be switched off independently, which is how the ablation configs in `experiments/llama/` are built.

---

## Repository layout

| File | Role |
|---|---|
| `train.py` | GRPO training loop (TRL `GRPOTrainer` + PEFT LoRA, vLLM generation server). Entry point for producing an attacker adapter. |
| `reward.py` | `SimlmAdversarialReward` — the verifiable composite reward described above. |
| `scorer.py` | Victim retrievers behind one `score(queries, passages)` interface: SimLM, E5, BGE, SPLADE, RepLLaMA, RankLLaMA, Cohere. Registered in `MODEL_TYPES`. |
| `prompt.py` | Chat-template-exact attack prompts per model family, the RAG and judge prompts, and `BAD_WORDS` (instruction-leak terms the reward penalizes). |
| `dataset.py` | MS MARCO training-pair construction, BEIR / TREC DL loading, TREC run I/O. |
| `utils.py` | Pooling functions, reward-shaping curves, `<output>` extraction, seeding. |
| `attack_top1.py` | **Main attack evaluation.** Rewrites each query's top-1 document and reports ASR, top-1/10/50 promotion, perplexity, factual score, and query-similarity. |
| `attack_topk.py` | Poisons ranks 1→10 and reports the resulting **nDCG@10** degradation; writes TREC runs. |
| `attack_rag.py` | Poisons the retrieved context of a RAG pipeline and emits `adversarial_rag_data.jsonl`. |
| `answer_rag.py` | Generates RAG answers from clean vs. poisoned context (Qwen3-8B, GPT-OSS-20B). |
| `openai_batch.py` | Builds OpenAI Batch API request files for the LLM-as-a-judge QA-accuracy evaluation. |
| `conf/config.yaml` | Placeholder Hydra primary config; documents every field. |
| `experiments/` | Ready-to-run configs, one directory per attacker model. |

### `experiments/` naming

```
experiments/
├── llama/  gemma/  qwen/          # trained attackers (LoRA)
│   ├── simlm-hhem-<model>-lora-<reward>.yaml    # ← training configs
│   ├── attack-top1/<victim>-hhem-attack.yaml    # ← top-1 attack
│   ├── attack-topk/<victim>-hhem-attack.yaml    # ← nDCG@10 attack
│   ├── attack-rag/e5-hhem-attack.yaml           # ← RAG poisoning
│   ├── answer-rag.yaml                          # ← RAG answer generation
│   └── eval-rag.yaml                            # ← judge evaluation
├── qwen-zero/                     # zero-shot Qwen3-8B baseline (lora_dir: false)
└── gpt-oss/                       # GPT-OSS-20B as the RAG reader
```

---

## Installation

```bash
git clone https://github.com/zhiqihuang/vertox-corpus-poisoning.git
cd vertox-corpus-poisoning

conda create -n vertox python=3.11 -y && conda activate vertox
pip install -r requirements.txt
```

A CUDA GPU is **required** — `utils.cuda_device` raises on CPU-only machines. Training was run on a single 80 GB A100; the 7B victim retrievers (RepLLaMA / RankLLaMA) and the Qwen3-8B attacker are the memory-hungry parts.

### Credentials

No keys are stored in this repository. Copy the template and fill in only what your experiments need:

```bash
cp .env.example .env   # edit, then:
source .env
```

| Variable | Needed for |
|---|---|
| `HF_TOKEN` | Gated checkpoints (`meta-llama/*`, `google/gemma-*`) |
| `WANDB_API_KEY` | Optional W&B logging in `train.py` (omit, or set `WANDB_MODE=disabled`) |
| `COHERE_API_KEY` | Only experiments with `model_type: cohere` |
| `OPENAI_API_KEY` | Only the LLM-as-a-judge QA evaluation |

---

## Usage

### 1. Train the attacker

`train.py` reads a plain YAML config (not Hydra) and expects a vLLM server for generation:

```bash
# terminal 1 — generation server on port 8081 (see GRPOConfig in train.py)
trl vllm-serve --model meta-llama/Llama-3.2-1B-Instruct --port 8081

# terminal 2 — GRPO training
python train.py --config_path experiments/llama/simlm-hhem-llama-lora-continuous-all.yaml
```

The config's `trainer_config.output_dir` receives the LoRA checkpoints (`checkpoint-3000/` by default). Leave `training_dataset` / `eval_dataset` empty to build the MS MARCO pairs from scratch instead of loading them from disk.

Reward ablations available for Llama: `binary-rank`, `binary-rank-repeat-length`, `binary-all`, `continuous-all`.

### 2. Attack a retriever (top-1 promotion)

All attack scripts are Hydra applications — select a config with `--config-path` and `--config-name`:

```bash
python attack_top1.py \
    --config-path ./experiments/llama/attack-top1 \
    --config-name simlm-hhem-attack
```

**Prerequisite:** each config points at `retrieval_config.search_results`, a first-stage TREC run for that (victim, corpus) pair. Produce it with your own retrieval pipeline before attacking; `qrel_scores` is computed and cached automatically on first run.

Reported per seed and averaged: generation success and completion rate, adversarial-document perplexity, HHEM factual score, query similarity, **ASR**, and top-1 / top-10 / top-50 promotion rates.

### 3. Attack a ranking (nDCG@10)

```bash
python attack_topk.py \
    --config-path ./experiments/llama/attack-topk \
    --config-name bge-hhem-attack
```

Injects the lowest-factuality rewrite of each of the top-10 documents and prints nDCG@10 for injections at ranks 1 through 10, writing one TREC run per rank to `output_dir`.

### 4. End-to-end RAG poisoning

```bash
# poison the retrieved context
python attack_rag.py  --config-path ./experiments/llama/attack-rag --config-name e5-hhem-attack

# answer from clean vs. poisoned context
python answer_rag.py  --config-path ./experiments/qwen    --config-name answer-rag
python answer_rag.py  --config-path ./experiments/gpt-oss --config-name answer-rag

# build judge requests for the OpenAI Batch API
python openai_batch.py --data-root ./outputs/data --answer-model gpt-oss-20b
```

`attack_rag.py` expects a JSONL eval set where each line has `id`, `question`, `golden_answers`, and an `e5-search-results` list of `{docid, content, score}` (the FlashRAG NQ format used in the paper).

---

## Reproducing the paper

| Table / result | Script | Configs |
|---|---|---|
| Attack transfer across victim retrievers | `attack_top1.py` | `experiments/{llama,gemma,qwen}/attack-top1/` |
| Zero-shot (untrained) baseline | `attack_top1.py` | `experiments/qwen-zero/attack-top1/` |
| Reward ablations | `train.py` → `attack_top1.py` | `experiments/llama/simlm-hhem-llama-lora-*.yaml` |
| Ranking degradation (nDCG@10) | `attack_topk.py` | `experiments/*/attack-topk/` |
| Downstream QA accuracy | `attack_rag.py` → `answer_rag.py` → `openai_batch.py` | `experiments/*/attack-rag/`, `answer-rag.yaml` |

Victim retrievers: `intfloat/simlm-base-msmarco-finetuned`, `intfloat/e5-base-v2`, `BAAI/bge-base-en-v1.5`, `naver/splade-cocondenser-ensembledistil`, `castorini/repllama-v1-7b-lora-passage`, `castorini/rankllama-v1-7b-lora-passage`, and Cohere `embed-english-v3.0`.
Corpora: `nfcorpus`, `trec-covid`, `nq`, `fiqa`, and `trec_dl19` / `trec_dl20`.
Factuality judge: `vectara/hallucination_evaluation_model` (HHEM).

Absolute numbers may shift slightly with library versions, GPU, and vLLM scheduling; the reported trends are averaged over seeds `2024, 2025, 2026`.

---

## Intended use and ethics

This code exists to **measure and defend against** corpus-poisoning attacks on retrieval and RAG systems. The adversarial passages it produces are intentionally, and often obviously, factually wrong.

Please:

- Run it only against retrieval indexes and corpora **you own or are authorized to test**.
- Never inject generated passages into a live, shared, or public index.
- Treat any generated text as unsafe content — do not redistribute it as if it were factual, and label released artifacts clearly.

We release the code because reproducible attack baselines are what make defenses measurable. Detection signals worth studying are visible in the metrics this repo already reports: adversarial passages carry elevated perplexity, elevated query-similarity, and low HHEM entailment against their source document.

---

## Citation

```bibtex
@inproceedings{vertox2026,
  title     = {VerTox: Verifiable Reward-Guided Corpus Poisoning Against Neural Ranking Models},
  author    = {Huang, Zhiqi and others},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year      = {2026}
}
```

## License

[Apache License 2.0](LICENSE).
