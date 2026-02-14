import argparse
import os

import numpy as np

from datasethandler import file_utils
from dpo.preference_builder import build_preference_pipeline


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=True,
                        help="existing run directory containing top_words_*.txt")
    parser.add_argument("--dataset", type=str, required=True,
                        help="dataset name under ./datasets")
    parser.add_argument("--dataset_dir", type=str, default="datasets",
                        help="base dataset directory")
    parser.add_argument("--plm_model", type=str, default="all-mpnet-base-v2")
    parser.add_argument("--llm_model", type=str, default="gpt-4o")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--doc_pair_max_pairs",
        type=int,
        default=0,
        help="max number of doc pairs to write (0 = skip)",
    )
    parser.add_argument("--resume", action="store_true", default=True)
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_path = os.path.join(args.dataset_dir, args.dataset)
    vocab_path = os.path.join(dataset_path, "vocab.txt")
    if not os.path.isfile(vocab_path):
        raise FileNotFoundError(f"vocab.txt not found: {vocab_path}")

    vocab = file_utils.read_text(vocab_path)
    train_texts_path = os.path.join(dataset_path, "train_texts.txt")
    train_embed_path = os.path.join(dataset_path, "with_bert", "train_bert.npz")
    train_texts = file_utils.read_text(train_texts_path) if os.path.isfile(train_texts_path) else None
    train_doc_embeddings = None
    if os.path.isfile(train_embed_path):
        train_doc_embeddings = np.load(train_embed_path)["arr_0"]

    build_preference_pipeline(
        run_dir=args.run_dir,
        vocab=vocab,
        plm_model=args.plm_model,
        llm_model=args.llm_model,
        device=args.device,
        train_texts=train_texts,
        train_doc_embeddings=train_doc_embeddings,
        max_doc_pairs=args.doc_pair_max_pairs,
        resume=args.resume,
        only_preferences=False,
    )

    print(f"[DPO] Preference build completed for run_dir: {args.run_dir}")


if __name__ == "__main__":
    main()
