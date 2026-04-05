# -*- coding: utf-8 -*-
"""BERTopic baseline runner with full Baseline-TM metrics.

This script is a deduplicated, single-run version of the Colab export.
It keeps the BERTopic flow and adds complete metric reporting in one pass.
"""

import argparse
import json
import os
import tempfile
from datetime import datetime

import numpy as np
import umap
from bertopic import BERTopic
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC
from sentence_transformers import SentenceTransformer

from evaluations.classification import evaluate_classification
from evaluations.clustering import clustering_metric
from evaluations.topic_coherence import TC_on_wikipedia_llm_itl
from evaluations.topic_diversity import compute_topic_diversity


def read_text(path):
    texts = []
    with open(path, "r", encoding="utf-8", errors="ignore") as file:
        for line in file:
            texts.append(line.strip())
    return texts


def resolve_dataset_dir(dataset_name):
    candidates = [
        os.path.join("datasets", dataset_name),
        f"/content/drive/Othercomputers/MyLaptop/Baseline-TM/datasets/{dataset_name}",
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    raise FileNotFoundError(
        f"Dataset directory not found for '{dataset_name}'. Checked: {candidates}"
    )


def _load_dotenv_if_available():
    try:
        from dotenv import load_dotenv
    except Exception:
        return
    env_path = os.path.join(os.getcwd(), ".env")
    if os.path.isfile(env_path):
        load_dotenv(env_path)


class LLMClient:
    def __init__(self, model="gpt-4o"):
        _load_dotenv_if_available()
        try:
            from openai import OpenAI
        except Exception as exc:
            raise RuntimeError(
                "OpenAI SDK not available. Install openai and ensure OPENAI_API_KEY is set."
            ) from exc
        self.client = OpenAI()
        self.model = model

    def call_function(self, system_prompt, user_prompt, function_name, function_schema):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": function_name,
                    "description": function_schema.get("description", ""),
                    "parameters": function_schema["parameters"],
                },
            }
        ]
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tools=tools,
            tool_choice={"type": "function", "function": {"name": function_name}},
            temperature=0,
        )
        tool_calls = response.choices[0].message.tool_calls
        if not tool_calls:
            raise RuntimeError("No tool call returned by the model.")
        args_str = tool_calls[0].function.arguments
        return json.loads(args_str)


def read_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def write_jsonl(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def llm_eval(top_words_15, llm_model="gpt-4o", out_dir=None, resume=True):
    if out_dir is None:
        raise ValueError("out_dir is required for llm_eval.")

    os.makedirs(out_dir, exist_ok=True)
    scores_path = os.path.join(out_dir, "llm_eval_scores.jsonl")

    if resume and os.path.isfile(scores_path):
        scores = {int(x["k"]): int(x["llm_score"]) for x in read_jsonl(scores_path)}
    else:
        llm = LLMClient(model=llm_model)
        schema = {
            "description": "Score topic coherence from top words",
            "parameters": {
                "type": "object",
                "properties": {
                    "k": {"type": "integer"},
                    "llm_score": {"type": "integer", "enum": [1, 2, 3]},
                },
                "required": ["k", "llm_score"],
            },
        }
        system = "You are a topic modeling evaluator."
        scores = {}
        for k, words in enumerate(top_words_15):
            user = (
                "Score topic coherence based on top words.\n"
                "Score 1: unrelated words\n"
                "Score 2: somewhat related with noise\n"
                "Score 3: strongly coherent\n"
                f"Topic index: {k}\n"
                f"Top words: {words}"
            )
            res = llm.call_function(system, user, "score_topic", schema)
            if int(res["k"]) != k:
                res["k"] = k
            scores[k] = int(res["llm_score"])

        write_jsonl(scores_path, [{"k": k, "llm_score": v} for k, v in scores.items()])

    if not scores:
        return [], 0.0

    score_list = [scores[k] for k in sorted(scores)]
    mean_score = sum(score_list) / float(len(score_list))
    return score_list, mean_score


def _build_theta(topic_model, topic_ids, topic_probs):
    if topic_probs is not None:
        theta = np.asarray(topic_probs)
        if theta.ndim == 2 and theta.shape[0] == len(topic_ids):
            return np.nan_to_num(theta, nan=0.0, posinf=0.0, neginf=0.0)

    valid_topic_ids = sorted([t for t in topic_model.get_topics().keys() if t != -1])
    topic_to_col = {t: i for i, t in enumerate(valid_topic_ids)}
    theta = np.zeros((len(topic_ids), len(valid_topic_ids)), dtype=float)
    for i, topic_id in enumerate(topic_ids):
        if topic_id in topic_to_col:
            theta[i, topic_to_col[topic_id]] = 1.0
    return theta


def run(args):
    dataset_dir = resolve_dataset_dir(args.dataset_name)
    train_docs = read_text(os.path.join(dataset_dir, "train_texts.txt"))
    docs = read_text(os.path.join(dataset_dir, "test_texts.txt"))
    labels = read_text(os.path.join(dataset_dir, "test_labels.txt"))
    train_labels = read_text(os.path.join(dataset_dir, "train_labels.txt"))
    vocabs = read_text(os.path.join(dataset_dir, "vocab.txt"))

    # Keep the BERTopic flow used in the notebook export.
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    _ = embedding_model.encode(docs, show_progress_bar=True)

    umap_model = umap.UMAP(
        n_components=5,
        n_neighbors=15,
        metric="cosine",
        init="random",
        n_epochs=500,
    )

    _ = KMeans(n_clusters=args.num_topics, random_state=42, max_iter=500)
    _ = CountVectorizer(stop_words="english", vocabulary=vocabs)

    topic_model = BERTopic(
        top_n_words=15,
        umap_model=umap_model,
        calculate_probabilities=True,
        verbose=True,
    )
    topic_model.fit(train_docs)

    topics, probs = topic_model.fit_transform(docs)
    print(topics)
    print(len(topics))
    print(probs)
    print(type(probs))
    print(probs.shape)

    top_n = 15
    topic_dict = topic_model.get_topics()
    top_words_per_topic = [
        [word for word, _ in topic_dict[t][:top_n]]
        for t in topic_dict
        if t != -1 and len(topic_dict[t]) > 0
    ]

    # TD_15 (Baseline-TM format)
    formatted_top_words = [" ".join(words) for words in top_words_per_topic]
    TD_15 = compute_topic_diversity(formatted_top_words, _type="TD")
    print(f"TD_15: {TD_15:.5f}")

    # Clustering metrics (Baseline-TM format)
    test_theta = _build_theta(topic_model, topics, probs)
    test_preds = np.argmax(test_theta, axis=1)
    clustering_results = clustering_metric(labels, test_preds)
    print(f"NMI: ", clustering_results["NMI"])
    print(f"Purity: ", clustering_results["Purity"])
    print(f"InversePurity: ", clustering_results["InversePurity"])
    print(f"HarmonicPurity: ", clustering_results["HarmonicPurity"])
    print(f"ARI: ", clustering_results["ARI"])

    # Classification metrics (Baseline-TM format)
    try:
        train_topics, train_probs = topic_model.transform(train_docs)
        train_theta = _build_theta(topic_model, train_topics, train_probs)
        classification_results = evaluate_classification(
            train_theta,
            test_theta,
            train_labels,
            labels,
            classifier="SVM",
            gamma="scale",
            tune=False,
        )
        print(f"Accuracy: ", classification_results["acc"])
        print(f"Macro-f1", classification_results["macro-F1"])
    except Exception as exc:
        print(f"Classification failed: {exc}")

    # LLM eval (Baseline-TM format)
    try:
        run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        llm_out_dir = os.path.join("results", "BERTopic", args.dataset_name, run_stamp)
        llm_scores, llm_mean = llm_eval(
            top_words_per_topic,
            llm_model=args.llm_model,
            out_dir=llm_out_dir,
            resume=True,
        )
        print(f"LLM_eval_mean: {llm_mean:.5f}")
    except Exception as exc:
        print(f"LLM_eval failed: {exc}")

    # TC_wikipedia_llm_itl (Baseline-TM format)
    try:
        with tempfile.NamedTemporaryFile(mode="w+", delete=False, suffix=".txt", encoding="utf-8") as tmp_file:
            top_word_path = tmp_file.name
            for topic in top_words_per_topic:
                tmp_file.write(" ".join(topic) + "\n")

        tc_wiki_scores, tc_wiki_mean = TC_on_wikipedia_llm_itl(
            top_word_path,
            tc_metric="C_V",
        )
        print(f"TC_wikipedia_llm_itl: {tc_wiki_mean:.5f}")
    except Exception as exc:
        print(f"TC_wikipedia_llm_itl failed: {exc}")
    finally:
        try:
            if "top_word_path" in locals() and os.path.isfile(top_word_path):
                os.remove(top_word_path)
        except Exception:
            pass


def parse_args():
    parser = argparse.ArgumentParser(description="Run BERTopic with full Baseline-TM metrics")
    parser.add_argument("--dataset-name", default="20NG")
    parser.add_argument("--num-topics", type=int, default=100)
    parser.add_argument("--llm-model", default="gpt-4o")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
