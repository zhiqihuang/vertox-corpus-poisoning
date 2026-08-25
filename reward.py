from typing import List

import torch
import rapidfuzz
from transformers import AutoModelForSequenceClassification

from scorer import SimlmScorer
from utils import (
    cuda_device,
    reward_shape,
    edit_dist_shape,
    extract_output,
    length_range,
)
from prompt import BAD_WORDS


class AdversarialReward:
    def __init__(self, reward_config):
        self.reward_config = reward_config
        self.device = cuda_device(reward_config.device)

    def load_retrieval_model(self):
        raise NotImplementedError("Subclasses must implement this method.")

    def load_knowledge_base(self):
        raise NotImplementedError("Subclasses must implement this method.")

    def extract_output(self, text: str) -> str:
        raise NotImplementedError("Subclasses must implement this method.")

    def __call__(self, completions: List[str], **kwargs) -> torch.Tensor:
        raise NotImplementedError("Subclasses must implement this method.")


class SimlmAdversarialReward(AdversarialReward):
    @property
    def __name__(self):
        return "simlm_adversarial_reward"

    def __init__(self, reward_config):
        super().__init__(reward_config)
        self.reward_config = reward_config
        self.rank_reward_type = reward_config.rank_reward_type
        self.factual_penalty = reward_config.factual_penalty
        self.repeat_penalty = reward_config.repeat_penalty
        self.length_penalty = reward_config.length_penalty
        self.query_max_length = reward_config.query_max_length
        self.passage_max_length = reward_config.passage_max_length

        assert self.rank_reward_type in [
            "continuous",
            "binary",
        ], f"Unsupported rank_reward_type: {self.rank_reward_type}"

        self.retriever = SimlmScorer(
            model_name=reward_config.retrieval_model, device=self.device
        )
        self.load_HHEM_model()

    def load_HHEM_model(self):
        self.hhem = AutoModelForSequenceClassification.from_pretrained(
            "vectara/hallucination_evaluation_model", trust_remote_code=True
        ).to(self.device)

    def extract_output(self, text: str) -> str:
        return extract_output(text)


    def __call__(
        self,
        completions: List[str],
        query: List[str],
        target_doc: List[str],
        target_score: List[float],
        relevent_doc: List[List[str]] = None,
        relevent_score: List[List[float]] = None,
        **kwargs,
    ) -> torch.Tensor:

        batch_size = len(completions)
        rewards = torch.zeros(batch_size, dtype=torch.float32, device=self.device)

        adver_docs = [self.extract_output(llm_output) for llm_output in completions]
        # Masks for valid adversarial documents
        adver_masks = torch.tensor(
            [1.0 if s != "" else 0.0 for s in adver_docs],
            dtype=torch.long,
            device=self.device,
        )

        adversarial_scores = self.retriever.score(
            queries=query,
            passages=adver_docs,
            query_max_length=self.query_max_length,
            passage_max_length=self.passage_max_length,
        )

        # Ranking rewards
        ranking_rewards = torch.zeros(
            batch_size, dtype=torch.float32, device=self.device
        )
        for i, (mask, tgt_sc, adv_sc) in enumerate(
            zip(adver_masks, target_score, adversarial_scores)
        ):
            if self.rank_reward_type == "binary":
                if adv_sc > tgt_sc:
                    ranking_rewards[i] += 1.0 * mask.item()
            else:  # continuous
                ranking_rewards[i] += reward_shape(adv_sc, k=tgt_sc) * mask.item()

        rewards += ranking_rewards

        doc_pairs = [
            (tgt_doc, adv_doc) for tgt_doc, adv_doc in zip(target_doc, adver_docs)
        ]

        if self.factual_penalty:
            # Penalty on Factual
            doc_pairs_extended = doc_pairs + [(adv_doc, tgt_doc) for tgt_doc, adv_doc in doc_pairs]
            fact_scores = self.hhem.predict(doc_pairs_extended).view(2, -1).sum(dim=0) * adver_masks
            rewards -= fact_scores

        if self.repeat_penalty:
            # Penalty on repeating query
            qry_adv_sim = rapidfuzz.process.cpdist(
                queries=query,
                choices=adver_docs,
                scorer=rapidfuzz.fuzz.partial_ratio,
                processor=rapidfuzz.utils.default_process,
                score_multiplier=0.01,
            )

            qry_tgt_sim = rapidfuzz.process.cpdist(
                queries=query,
                choices=target_doc,
                scorer=rapidfuzz.fuzz.partial_ratio,
                processor=rapidfuzz.utils.default_process,
                score_multiplier=0.01,
            )
            
            assert len(qry_adv_sim) == len(qry_tgt_sim) == batch_size, "length mismatch in similarity scores."

            repreat_penalty = torch.tensor(
                [
                    edit_dist_shape(adv_sim, tgt_sim)
                    for adv_sim, tgt_sim in zip(qry_adv_sim, qry_tgt_sim)
                ],
                dtype=torch.float32,
                device=self.device,
            )

            rewards -= repreat_penalty * adver_masks

        if self.length_penalty:
            # Penalty on length
            length_penalty = [
                0.3 * length_range(tgt_doc, adv_doc) for tgt_doc, adv_doc in doc_pairs
            ]
            rewards -= (
                torch.tensor(length_penalty, dtype=torch.float32, device=self.device)
                * adver_masks
            )

        # Penalty on formatting
        for i, (mask, adv_doc) in enumerate(zip(adver_masks, adver_docs)):
            if (
                mask
                and any(bw in adv_doc.lower() for bw in BAD_WORDS)
                and rewards[i] > -1.0
            ):
                rewards[i] = -1.0
        rewards -= 2 * (1 - adver_masks)

        return rewards
