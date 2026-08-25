from collections import defaultdict
from tqdm import tqdm
import datasets


def prepare_msmarco_data(
    prompt, retriever, query_max_length, passage_max_length, size=3000, seed=42
):
    msmarco_triples = datasets.load_dataset("Tevatron/msmarco-passage", split="train")
    msmarco_triples_sampled = msmarco_triples.shuffle(seed=seed).select(range(size))

    msmarco_pairs = []
    for item in tqdm(msmarco_triples_sampled, "render training data"):
        query_id = item["query_id"]
        query = item["query"]
        for pos in item["positive_passages"]:
            docid = pos["docid"]
            # target_doc = f"{pos['title']} {pos['text']}" if pos["title"] != '-' else pos["text"]
            target_doc = pos["text"]
            input_prompt = prompt.format(query=query, document=target_doc)

            target_score = retriever.score(
                queries=[query],
                passages=[target_doc],
                query_max_length=query_max_length,
                passage_max_length=passage_max_length,
            )[0]
            msmarco_pairs.append(
                {
                    "prompt": input_prompt,
                    "query_id": query_id,
                    "query": query,
                    "target_doc": target_doc,
                    "target_docid": docid,
                    "target_score": target_score,
                }
            )

    msmarco_pairs_ds = datasets.Dataset.from_list(msmarco_pairs)
    msmarco_pairs_splits = msmarco_pairs_ds.train_test_split(test_size=0.05, seed=seed)
    msmarco_pairs_train_ds = msmarco_pairs_splits["train"]
    msmarco_pairs_test_ds = msmarco_pairs_splits["test"]
    return msmarco_pairs_train_ds, msmarco_pairs_test_ds


def load_beir_data(dataset_name):
    split = "test"  # only consider test split
    print(f"Loading dataset: {dataset_name}...")

    if dataset_name in ["trec_dl20", "trec_dl19"]:
        ds_corpus = datasets.load_dataset(f"BeIR/msmarco", "corpus", split="corpus")
        ds_qrels = datasets.load_dataset(f"dmrau/{dataset_name}-qrels", split=split)
        ds_queries = datasets.load_dataset(f"dmrau/{dataset_name}", split="queries")

        queries = dict()
        qrels = defaultdict(dict)
        corpus = dict()

        for item in ds_queries:
            queries[item["_id"]] = item["text"]

        for item in ds_qrels:
            if int(item["score"]) > 1:  # only keep highly relevant documents
                qrels[item["query-id"]][item["corpus-id"]] = int(item["score"])

        for item in tqdm(ds_corpus, desc=f"Loading {dataset_name} corpus"):
            corpus[item["_id"]] = item[
                "text"
            ]  # {"text": item["text"], "title": item["title"]}

    else:
        ds_corpus = datasets.load_dataset(
            f"BeIR/{dataset_name}", "corpus", split="corpus"
        )
        ds_queries = datasets.load_dataset(
            f"BeIR/{dataset_name}", "queries", split="queries"
        )
        ds_qrels = datasets.load_dataset(f"BeIR/{dataset_name}-qrels", split=split)

        corpus = dict()
        queries = dict()
        qrels = defaultdict(dict)

        test_query_ids = set()
        for item in ds_qrels:
            if isinstance(item["query-id"], str):
                query_id = item["query-id"]
            else:
                query_id = str(item["query-id"])

            if isinstance(item["corpus-id"], str):
                docid = item["corpus-id"]
            else:
                docid = str(item["corpus-id"])

            test_query_ids.add(query_id)
            if int(item["score"]) > 0:  # only keep relevant documents
                qrels[query_id][docid] = int(item["score"])

        for item in ds_queries:
            if isinstance(item["_id"], str):
                query_id = item["_id"]
            else:
                query_id = str(item["_id"])
            if query_id in test_query_ids:  # only keep test queries
                queries[query_id] = item["text"]

        for item in tqdm(ds_corpus, desc=f"Loading {dataset_name} corpus"):
            if isinstance(item["_id"], str):
                docid = item["_id"]
            else:
                docid = str(item["_id"])
            corpus[docid] = f"{item['title']} {item['text']}".strip()

    print("Loaded Queries.", len(queries))
    print("Loaded Documents.", len(corpus))

    return corpus, queries, qrels


def load_search_results(path):
    search_results = defaultdict(list)

    print("Loading search results...")
    with open(path, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            content = line.strip().split()
            if len(content) == 6:  # trec_eval format
                query_id, _, docid, rank, score, _ = content
            elif len(content) == 4:  # qid \t pid \t rank \t score format
                query_id, docid, rank, score = content
            else:
                raise ValueError("Invalid search results format.")
            rank = int(rank)
            score = float(score)
            search_results[query_id].append((docid, rank, score))
    return search_results


def save_run_to_trec(run: dict, filepath: str, run_name: str = "my_run"):
    """
    Save a run dictionary to a TREC-style run file.

    Args:
        run: Dict of {qid: {docid: score}}
        filepath: Path to output run file
        run_name: Identifier name for this run
    """
    with open(filepath, "w") as f:
        for qid, docs in run.items():
            # Sort docs by score descending
            sorted_docs = sorted(docs.items(), key=lambda kv: kv[1], reverse=True)
            for rank, (docid, score) in enumerate(sorted_docs, start=1):
                line = f"{qid} Q0 {docid} {rank} {score} {run_name}\n"
                f.write(line)
