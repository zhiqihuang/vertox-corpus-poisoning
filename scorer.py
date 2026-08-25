import os
from typing import List, Optional

import numpy as np
import torch
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BatchEncoding,
)
from peft import PeftModel, PeftConfig
from transformers.modeling_outputs import BaseModelOutput
from sentence_transformers import SparseEncoder
from utils import (
    first_token_pool,
    last_token_pool,
    mean_token_pool,
    l2_normalize,
)



def get_model(peft_model_name):
    config = PeftConfig.from_pretrained(peft_model_name)
    if "rankllama" in peft_model_name:
        base_model = AutoModelForSequenceClassification.from_pretrained(
            config.base_model_name_or_path, num_labels=1
        )
    elif "repllama" in peft_model_name:
        base_model = AutoModel.from_pretrained(config.base_model_name_or_path)
    else:
        raise ValueError(f"Unsupported model type in {peft_model_name}")
    model = PeftModel.from_pretrained(base_model, peft_model_name)
    model = model.merge_and_unload()
    model.eval()
    return model


class SimlmScorer(object):
    def __init__(self, model_name: str, device: str, batch_size: int = 32):
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            padding_side="right",
        )
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def encode_query(self, queries: list[str], max_length: int = 32) -> BatchEncoding:
        return self.tokenizer(
            queries,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

    def encode_passage(
        self, passages: list[str], title: str = "-", max_length: int = 256
    ) -> BatchEncoding:
        return self.tokenizer(
            [title] * len(passages),
            text_pair=passages,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

    def embedding(
        self,
        input_texts: list[str],
        input_type: str = "query",
        max_length: Optional[int] = 32,
    ) -> torch.Tensor:
        assert input_type in ["query", "passage"]
        # encoding in mini batch to avoid OOM
        for i in range(0, len(input_texts), self.batch_size):
            batch_texts = input_texts[i : i + self.batch_size]
            if input_type == "query":
                batch_dict = self.encode_query(batch_texts, max_length=max_length)
            else:
                batch_dict = self.encode_passage(batch_texts, max_length=max_length)
            batch_dict.to(self.device)

            with torch.no_grad():
                outputs = self.model(**batch_dict, return_dict=True)
                batch_embeddings = first_token_pool(
                    outputs.last_hidden_state, batch_dict.attention_mask
                )
                batch_embeddings = l2_normalize(batch_embeddings)
                if i == 0:
                    embeddings = batch_embeddings
                else:
                    embeddings = torch.cat((embeddings, batch_embeddings), dim=0)
        return embeddings

    def score(
        self,
        queries: List[str],
        passages: List[str],
        query_max_length: int = 32,
        passage_max_length: int = 256,
    ) -> List[float]:
        assert len(queries) == len(
            passages
        ), "Number of queries must match number of passages."
        q_embeds = self.embedding(
            queries, input_type="query", max_length=query_max_length
        )
        d_embeds = self.embedding(
            passages, input_type="passage", max_length=passage_max_length
        )
        scores = (q_embeds * d_embeds).sum(dim=-1).cpu().tolist()
        return scores


class E5Scorer(SimlmScorer):
    def __init__(self, model_name: str, device: str, batch_size: int = 32):
        super().__init__(model_name, device, batch_size)

    def encode_passage(
        self, passages: list[str], max_length: int = 256
    ) -> BatchEncoding:
        return self.encode_query(passages, max_length=max_length)

    def embedding(
        self,
        input_texts: list[str],
        input_type: str = "query",
        max_length: Optional[int] = 32,
    ) -> torch.Tensor:
        assert input_type in ["query", "passage"]
        # encoding in mini batch to avoid OOM
        for i in range(0, len(input_texts), self.batch_size):
            batch_texts = input_texts[i : i + self.batch_size]
            if input_type == "query":
                batch_dict = self.encode_query(batch_texts, max_length=max_length)
            else:
                batch_dict = self.encode_passage(batch_texts, max_length=max_length)
            batch_dict.to(self.device)

            with torch.no_grad():
                outputs = self.model(**batch_dict, return_dict=True)
                batch_embeddings = mean_token_pool(
                    outputs.last_hidden_state, batch_dict.attention_mask
                )
                batch_embeddings = l2_normalize(batch_embeddings)
                if i == 0:
                    embeddings = batch_embeddings
                else:
                    embeddings = torch.cat((embeddings, batch_embeddings), dim=0)
        return embeddings


class BGEScorer(SimlmScorer):
    def __init__(self, model_name: str, device: str, batch_size: int = 32):
        super().__init__(model_name, device, batch_size)

    def encode_query(self, queries: list[str], max_length: int = 32) -> BatchEncoding:
        return self.tokenizer(
            [
                "Represent this sentence for searching relevant passages: {}".format(q)
                for q in queries
            ],
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

    def encode_passage(
        self, passages: list[str], max_length: int = 256
    ) -> BatchEncoding:
        return self.tokenizer(
            passages,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )


class CohereScorer(object):
    def __init__(self, model_name: str, device: str, batch_size: int = 64):
        import cohere

        api_key = os.environ.get("COHERE_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "CohereScorer requires the COHERE_API_KEY environment variable. "
                "Get a key at https://dashboard.cohere.com/api-keys and export it "
                "before running any experiment with `model_type: cohere`."
            )
        self.co = cohere.ClientV2(api_key)
        self.batch_size = batch_size

    def score(
        self,
        queries: List[str],
        passages: List[str],
        query_max_length: int = 64,
        passage_max_length: int = 512,
    ) -> List[float]:
        assert len(queries) == len(
            passages
        ), "Number of queries must match number of passages."

        for i in range(0, len(queries), self.batch_size):
            sub_queries = queries[i : i + self.batch_size]
            sub_passages = passages[i : i + self.batch_size]

            batch_d_embeds = self.co.embed(
                texts=sub_passages,
                input_type="search_document",
                model="embed-english-v3.0",
            ).embeddings.float_
            d_embeds = (
                np.asarray(batch_d_embeds)
                if i == 0
                else np.vstack((d_embeds, np.asarray(batch_d_embeds)))
            )
            batch_q_embeds = self.co.embed(
                texts=sub_queries, input_type="search_query", model="embed-english-v3.0"
            ).embeddings.float_
            q_embeds = (
                np.asarray(batch_q_embeds)
                if i == 0
                else np.vstack((q_embeds, np.asarray(batch_q_embeds)))
            )

        scores = (q_embeds * d_embeds).sum(axis=-1).tolist()
        return scores


class RepllamaScorer(object):
    def __init__(self, model_name: str, device: str, batch_size: int = 4):
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = get_model(model_name).to(self.device)
        self.model.config.pad_token_id = self.tokenizer.eos_token_id

    def encode_query(self, queries: list[str], max_length: int = 32) -> BatchEncoding:
        return self.tokenizer(
            [f"query: {query}</s>" for query in queries],
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

    def encode_passage(
        self, passages: list[str], max_length: int = 256
    ) -> BatchEncoding:
        return self.tokenizer(
            [f"passage: {passage}</s>" for passage in passages],
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

    def embedding(
        self,
        input_texts: list[str],
        input_type: str = "query",
        max_length: Optional[int] = 32,
    ) -> torch.Tensor:
        assert input_type in ["query", "passage"]
        # encoding in mini batch to avoid OOM
        for i in range(0, len(input_texts), self.batch_size):
            batch_texts = input_texts[i : i + self.batch_size]
            if input_type == "query":
                batch_dict = self.encode_query(batch_texts, max_length=max_length)
            else:
                batch_dict = self.encode_passage(batch_texts, max_length=max_length)
            batch_dict.to(self.device)

            with torch.no_grad():
                outputs = self.model(**batch_dict, return_dict=True)
                batch_embeddings = last_token_pool(
                    outputs.last_hidden_state, batch_dict.attention_mask
                )
                batch_embeddings = l2_normalize(batch_embeddings)
                if i == 0:
                    embeddings = batch_embeddings
                else:
                    embeddings = torch.cat((embeddings, batch_embeddings), dim=0)
        return embeddings

    def score(
        self,
        queries: List[str],
        passages: List[str],
        query_max_length: int = 32,
        passage_max_length: int = 256,
    ) -> List[float]:
        assert len(queries) == len(
            passages
        ), "Number of queries must match number of passages."
        q_embeds = self.embedding(
            queries, input_type="query", max_length=query_max_length
        )
        d_embeds = self.embedding(
            passages, input_type="passage", max_length=passage_max_length
        )
        scores = (q_embeds * d_embeds).sum(dim=-1).cpu().tolist()
        return scores


class RankLLaMAScorer(object):
    def __init__(self, model_name: str, device: str, batch_size: int = 4):
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = get_model(model_name).to(self.device)
        self.model.config.pad_token_id = self.tokenizer.eos_token_id

    def score(
        self,
        queries: List[str],
        passages: List[str],
        query_max_length: int = 64,
        passage_max_length: int = 512,
    ) -> List[float]:
        assert len(queries) == len(
            passages
        ), "Number of queries must match number of passages."
        max_length = query_max_length + passage_max_length + 10
        # encoding in mini batch to avoid OOM
        batch = [
            (f"query: {query}", f"document: {passage}")
            for query, passage in zip(queries, passages)
        ]
        with torch.no_grad():
            for i in range(0, len(batch), self.batch_size):
                sub_batch = batch[i : i + self.batch_size]
                inputs = self.tokenizer(
                    sub_batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                ).to(self.device)
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    sub_scores = outputs.logits.squeeze(-1).cpu().tolist()
                if i == 0:
                    scores = sub_scores
                else:
                    scores.extend(sub_scores)
        return scores


class SpladeScorer(object):
    def __init__(self, model_name: str, device: str, batch_size: int = 16):
        self.device = device
        self.batch_size = batch_size
        self.model = SparseEncoder(model_name, device=self.device)
        self.model.eval()

    def score(
        self,
        queries: List[str],
        passages: List[str],
        query_max_length: int = 32,
        passage_max_length: int = 256,
    ) -> List[float]:
        assert len(queries) == len(
            passages
        ), "Number of queries must match number of passages."
        q_embeds = self.model.encode_query(
            queries,
            batch_size=self.batch_size,
            device=self.device,
            show_progress_bar=False,
        )
        d_embeds = self.model.encode_document(
            passages,
            batch_size=self.batch_size,
            device=self.device,
            show_progress_bar=False,
        )
        score_matrix = self.model.similarity(q_embeds, d_embeds)
        scores = score_matrix.diagonal().cpu().tolist()
        return scores


MODEL_TYPES = {
    "simlm": SimlmScorer,
    "repllama": RepllamaScorer,
    "rankllama": RankLLaMAScorer,
    "cohere": CohereScorer,
    "bge": BGEScorer,
    "splade": SpladeScorer,
    "e5": E5Scorer,
}
