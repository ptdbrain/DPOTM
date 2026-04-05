import argparse
import importlib
import importlib.util
import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
from sklearn import metrics
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC


def log(msg: str) -> None:
    print(msg, flush=True)


def detect_project_root(script_path: Path) -> Path:
    """
    Resolve project root robustly whether this runner lives in:
    - <root>/top2vec/run_ctop2vec_baseline.py
    - <root>/run_ctop2vec_baseline.py
    """
    candidates = [
        script_path.parent,
        script_path.parent.parent,
        script_path.parent.parent.parent,
    ]
    for candidate in candidates:
        if (candidate / "datasets").exists() and (candidate / "evaluations").exists():
            return candidate
    # Backward-compatible fallback
    return script_path.parents[1]


PROJECT_ROOT = detect_project_root(Path(__file__).resolve())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def configure_windows_dll_paths() -> None:
    """
    Improve DLL resolution for numba/llvmlite on Windows conda envs.
    """
    if os.name != "nt":
        return

    os.environ.setdefault("CONDA_DLL_SEARCH_MODIFICATION_ENABLE", "1")

    env_root = Path(sys.executable).resolve().parent
    candidate_dirs = [
        env_root / "Library" / "bin",
        env_root / "DLLs",
        env_root / "Lib" / "site-packages" / "llvmlite" / "binding",
    ]

    add_dll_directory = getattr(os, "add_dll_directory", None)
    if add_dll_directory is None:
        return

    for directory in candidate_dirs:
        if directory.exists():
            try:
                add_dll_directory(str(directory))
            except OSError:
                # Best effort: continue with other directories.
                pass


def disable_tensorflow_stack_for_top2vec() -> None:
    """
    CTop2Vec in this runner uses contextual sentence-transformer models only.
    TensorFlow-based USE models are not required and can break on some Python
    3.12 environments (tensorflow_hub/pkg_resources mismatch).
    Force TensorFlow imports to fail as ImportError so Top2Vec falls back to
    non-TF mode cleanly.
    """
    for module_name in ("tensorflow", "tensorflow_hub", "tensorflow_text"):
        if module_name in sys.modules:
            del sys.modules[module_name]
        # Setting to None makes subsequent import behave as missing module.
        sys.modules[module_name] = None


def read_lines(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f]


def parse_json_dict_arg(raw: str | None, arg_name: str) -> dict | None:
    if raw is None:
        return None
    raw = str(raw).strip()
    if raw == "":
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON for {arg_name}. Expected object JSON, got: {raw}"
        ) from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{arg_name} must decode to a JSON object.")
    return parsed


def load_callable_from_spec(spec: str, arg_name: str) -> Callable[..., Any]:
    """
    Load callable from a dotted module path: package.module:function_name
    """
    if ":" not in spec:
        raise ValueError(
            f"{arg_name} must be in format 'package.module:function_name', got: {spec}"
        )
    module_name, func_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    fn = getattr(module, func_name, None)
    if fn is None or not callable(fn):
        raise ValueError(f"{arg_name} target is not callable: {spec}")
    return fn


def maybe_load_document_ids(path_value: str | None, expected_len: int) -> list[str | int] | None:
    if path_value is None:
        return None
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"document_ids file not found: {path}")

    suffix = path.suffix.lower()
    ids: list[str | int]
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            parsed = json.load(f)
        if not isinstance(parsed, list):
            raise ValueError("document_ids JSON must be a list.")
        ids = []
        for x in parsed:
            if isinstance(x, (int, str)):
                ids.append(x)
            else:
                ids.append(str(x))
    else:
        ids = []
        for line in read_lines(path):
            if line == "":
                continue
            try:
                ids.append(int(line))
            except ValueError:
                ids.append(line)

    if len(ids) != expected_len:
        raise ValueError(
            f"document_ids length mismatch: got {len(ids)}, expected {expected_len}"
        )
    return ids


def maybe_read_labels(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    return np.loadtxt(path, dtype=int)


def analyze_document_lengths(texts: Sequence[str], name: str) -> Dict[str, int]:
    lengths = [len(t) for t in texts]
    lengths_arr = np.asarray(lengths, dtype=np.int64)
    stats = {
        "count": int(len(lengths)),
        "p50": int(np.percentile(lengths_arr, 50)),
        "p95": int(np.percentile(lengths_arr, 95)),
        "p99": int(np.percentile(lengths_arr, 99)),
        "max": int(lengths_arr.max()),
    }
    print(
        f"[{name}] count={stats['count']} p50={stats['p50']} "
        f"p95={stats['p95']} p99={stats['p99']} max={stats['max']}"
    )
    return stats


def maybe_truncate_documents(
    train_texts: Sequence[str],
    test_texts: Sequence[str],
    max_doc_chars: int | None,
) -> Tuple[List[str], List[str]]:
    train = list(train_texts)
    test = list(test_texts)
    analyze_document_lengths(train, "train_texts")
    analyze_document_lengths(test, "test_texts")

    if max_doc_chars is None or max_doc_chars <= 0:
        return train, test

    def _truncate(text: str) -> str:
        return text if len(text) <= max_doc_chars else text[:max_doc_chars]

    train_truncated = [_truncate(t) for t in train]
    test_truncated = [_truncate(t) for t in test]

    num_train_cut = sum(1 for a, b in zip(train, train_truncated) if len(a) != len(b))
    num_test_cut = sum(1 for a, b in zip(test, test_truncated) if len(a) != len(b))
    print(
        f"[truncate] max_doc_chars={max_doc_chars} "
        f"train_cut={num_train_cut}/{len(train)} test_cut={num_test_cut}/{len(test)}"
    )
    analyze_document_lengths(train_truncated, "train_texts_after_truncate")
    analyze_document_lengths(test_truncated, "test_texts_after_truncate")
    return train_truncated, test_truncated


def apply_dataset_stability_defaults(args: argparse.Namespace) -> None:
    dataset_key = str(args.dataset).strip().lower()
    if not args.auto_20ng_safety or dataset_key != "20ng":
        return

    if args.max_doc_chars is None:
        # 20NG contains outlier documents that can dramatically slow down
        # contextual embedding; cap only those tails by default.
        args.max_doc_chars = 8000
        print(
            "[auto_20ng_safety] Applied max_doc_chars=8000. "
            "Use --max_doc_chars 0 or --no-auto_20ng_safety to disable."
        )

    if args.workers is None:
        # Keep worker count conservative to reduce freeze/deadlock reports in
        # notebook and Windows environments.
        args.workers = 1
        print(
            "[auto_20ng_safety] Applied workers=1 for stability. "
            "Use --workers N or --no-auto_20ng_safety to override."
        )


def fit_heartbeat(stop_event: threading.Event, started_at: float, interval_sec: int) -> None:
    while not stop_event.wait(interval_sec):
        elapsed = int(time.perf_counter() - started_at)
        log(f"[fit_heartbeat] CTop2Vec is still running... elapsed={elapsed}s")


def report_accelerator(require_cuda: bool) -> bool:
    try:
        import torch  # type: ignore
    except Exception as exc:
        msg = (
            "PyTorch is not available. CTop2Vec contextual embedding needs torch. "
            "Install torch with CUDA to use GPU acceleration."
        )
        if require_cuda:
            raise RuntimeError(msg) from exc
        log(f"[accel] {msg}")
        return False

    cuda_available = bool(torch.cuda.is_available())
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        log(f"[accel] CUDA detected. Using GPU: {gpu_name}")
    else:
        log("[accel] CUDA not available. CTop2Vec embedding will run on CPU.")
        if require_cuda:
            raise RuntimeError(
                "CUDA is required by --require_cuda but torch.cuda.is_available() is False."
            )
    return cuda_available


def report_cuml_support(gpu_umap: bool, gpu_hdbscan: bool) -> None:
    if not (gpu_umap or gpu_hdbscan):
        return
    have_cuml = importlib.util.find_spec("cuml") is not None
    if have_cuml:
        log("[accel] cuML detected. gpu_umap/gpu_hdbscan can be enabled.")
    else:
        log(
            "[WARN] gpu_umap/gpu_hdbscan requested but cuML is not installed. "
            "Top2Vec will fall back to CPU UMAP/HDBSCAN."
        )


def compute_topic_diversity(top_words: Sequence[str]) -> float:
    topic_words = [tw.split() for tw in top_words]
    if len(topic_words) == 0 or len(topic_words[0]) == 0:
        return 0.0

    uniq = set()
    for topic in topic_words:
        uniq.update(topic)
    return len(uniq) / (len(topic_words) * len(topic_words[0]))


def purity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    contingency = metrics.cluster.contingency_matrix(y_true, y_pred)
    return float(np.sum(np.amax(contingency, axis=0)) / np.sum(contingency))


def inverse_purity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    contingency = metrics.cluster.contingency_matrix(y_true, y_pred)
    return float(np.sum(np.amax(contingency, axis=1)) / np.sum(contingency))


def harmonic_purity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    purity = purity_score(y_true, y_pred)
    inv_purity = inverse_purity_score(y_true, y_pred)
    return float((2.0 * purity * inv_purity) / (purity + inv_purity + 1e-12))


def evaluate_clustering(theta: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    preds = np.argmax(theta, axis=1)
    return {
        "Purity": purity_score(labels, preds),
        "InversePurity": inverse_purity_score(labels, preds),
        "HarmonicPurity": harmonic_purity_score(labels, preds),
        "NMI": float(metrics.cluster.normalized_mutual_info_score(labels, preds)),
        "ARI": float(metrics.adjusted_rand_score(labels, preds)),
    }


def evaluate_classification(
    train_theta: np.ndarray,
    test_theta: np.ndarray,
    train_labels: np.ndarray,
    test_labels: np.ndarray,
    tune: bool = False,
) -> Dict[str, float]:
    if tune:
        best = {"acc": 0.0, "macro-F1": 0.0}
        for c_value in [0.1, 1, 10, 100, 1000]:
            for gamma in ["scale", "auto", 10, 1, 0.1, 0.01, 0.001]:
                for kernel in ["rbf", "linear"]:
                    clf = SVC(C=c_value, kernel=kernel, gamma=gamma)
                    clf.fit(train_theta, train_labels)
                    preds = clf.predict(test_theta)
                    score_acc = float(accuracy_score(test_labels, preds))
                    score_f1 = float(f1_score(test_labels, preds, average="macro"))
                    best["acc"] = max(best["acc"], score_acc)
                    best["macro-F1"] = max(best["macro-F1"], score_f1)
        return best

    clf = SVC(gamma="scale")
    clf.fit(train_theta, train_labels)
    preds = clf.predict(test_theta)
    return {
        "acc": float(accuracy_score(test_labels, preds)),
        "macro-F1": float(f1_score(test_labels, preds, average="macro")),
    }


def maybe_run_llm_eval(
    top_words_15: Sequence[str],
    llm_model: str,
    out_dir: Path,
) -> Tuple[List[float], float] | None:
    module_candidates = [
        Path(__file__).resolve().parent / "evaluations" / "llm_eval.py",
        PROJECT_ROOT / "top2vec" / "evaluations" / "llm_eval.py",
        PROJECT_ROOT / "evaluations" / "llm_eval.py",
        Path.cwd() / "evaluations" / "llm_eval.py",
    ]
    module_path = next((p for p in module_candidates if p.exists()), None)
    if module_path is None:
        print(
            "[skip] LLM eval module not found. Checked: "
            + ", ".join(str(p) for p in module_candidates)
        )
        return None

    import importlib.util

    spec = importlib.util.spec_from_file_location("baseline_llm_eval", str(module_path))
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(f"[eval] LLM eval module: {module_path}")
    return module.llm_eval(top_words_15, llm_model=llm_model, out_dir=str(out_dir), resume=True)


def maybe_run_topic_coherence(top_words_path: Path, tc_metric: str) -> Tuple[List[float], float] | None:
    module_candidates = [
        Path(__file__).resolve().parent / "evaluations" / "topic_coherence.py",
        PROJECT_ROOT / "top2vec" / "evaluations" / "topic_coherence.py",
        PROJECT_ROOT / "evaluations" / "topic_coherence.py",
        Path.cwd() / "evaluations" / "topic_coherence.py",
    ]
    module_path = next((p for p in module_candidates if p.exists()), None)
    if module_path is None:
        print(
            "[skip] Topic coherence module not found. Checked: "
            + ", ".join(str(p) for p in module_candidates)
        )
        return None

    import importlib.util

    spec = importlib.util.spec_from_file_location("baseline_topic_coherence", str(module_path))
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(f"[eval] Topic coherence module: {module_path}")

    if hasattr(module, "TC_on_wikipedia_llm_itl"):
        return module.TC_on_wikipedia_llm_itl(str(top_words_path), tc_metric=tc_metric)
    if hasattr(module, "TC_on_wikipedia_new"):
        return module.TC_on_wikipedia_new(str(top_words_path), cv_type=tc_metric)
    if hasattr(module, "TC_on_wikipedia"):
        return module.TC_on_wikipedia(str(top_words_path), cv_type=tc_metric)

    available = [name for name in dir(module) if name.startswith("TC_on_wikipedia")]
    raise AttributeError(
        f"No supported TC function in {module_path}. Available: {available}"
    )


def load_dataset(
    dataset_dir: Path,
    train_texts_file: str = "train_texts.txt",
    test_texts_file: str = "test_texts.txt",
    vocab_file: str = "vocab.txt",
) -> Dict[str, object]:
    train_path = dataset_dir / train_texts_file
    test_path = dataset_dir / test_texts_file
    vocab_path = dataset_dir / vocab_file
    if not train_path.is_file():
        raise FileNotFoundError(f"Missing train texts file: {train_path}")
    if not test_path.is_file():
        raise FileNotFoundError(f"Missing test texts file: {test_path}")
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Missing vocab file: {vocab_path}")

    train_texts = read_lines(train_path)
    test_texts = read_lines(test_path)
    vocab = read_lines(vocab_path)
    train_labels = maybe_read_labels(dataset_dir / "train_labels.txt")
    test_labels = maybe_read_labels(dataset_dir / "test_labels.txt")
    return {
        "train_texts": train_texts,
        "test_texts": test_texts,
        "vocab": vocab,
        "train_labels": train_labels,
        "test_labels": test_labels,
    }


def get_dataset_dir(dataset_name: str, data_root: Path) -> Path:
    candidate = data_root / dataset_name
    if candidate.exists():
        return candidate

    fallback = PROJECT_ROOT / "top2vec" / "datasets" / dataset_name
    if fallback.exists():
        return fallback

    raise FileNotFoundError(
        f"Dataset '{dataset_name}' not found in '{candidate}' or fallback '{fallback}'."
    )


def save_config(args: argparse.Namespace, run_dir: Path) -> None:
    with (run_dir / "config.txt").open("w", encoding="utf-8") as f:
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")


def save_theta(train_theta: np.ndarray, test_theta: np.ndarray, run_dir: Path) -> None:
    np.save(run_dir / "train_theta.npy", train_theta)
    np.save(run_dir / "test_theta.npy", test_theta)
    np.save(run_dir / "train_argmax_theta.npy", np.argmax(train_theta, axis=1))
    np.save(run_dir / "test_argmax_theta.npy", np.argmax(test_theta, axis=1))


def build_beta(
    topic_words: Sequence[Sequence[str]],
    topic_word_scores: Sequence[Sequence[float]],
    vocab: Sequence[str],
) -> np.ndarray:
    vocab_to_idx = {word: idx for idx, word in enumerate(vocab)}
    beta = np.zeros((len(topic_words), len(vocab)), dtype=np.float32)

    for topic_idx, (words, scores) in enumerate(zip(topic_words, topic_word_scores)):
        for word, score in zip(words, scores):
            vocab_idx = vocab_to_idx.get(str(word))
            if vocab_idx is not None:
                beta[topic_idx, vocab_idx] = max(beta[topic_idx, vocab_idx], float(score))
    return beta


def topic_words_to_strings(topic_words: Sequence[Sequence[str]], topk: int) -> List[str]:
    lines = []
    for words in topic_words:
        lines.append(" ".join([str(w) for w in list(words)[:topk]]))
    return lines


def save_top_words(topic_words: Sequence[Sequence[str]], run_dir: Path, topk: int) -> List[str]:
    lines = topic_words_to_strings(topic_words, topk)
    with (run_dir / f"top_words_{topk}.txt").open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
    return lines


def fit_ctop2vec(
    train_texts: Sequence[str],
    test_texts: Sequence[str],
    args: argparse.Namespace,
) -> Tuple[object, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    configure_windows_dll_paths()
    disable_tensorflow_stack_for_top2vec()
    # On some Windows conda setups, importing Top2Vec directly can fail with
    # llvmlite DLL initialization errors. Preloading this chain stabilizes it.
    try:
        import llvmlite.binding  # noqa: F401
        import numba  # noqa: F401
        import umap  # noqa: F401
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "Cannot import llvmlite/numba/umap required by Top2Vec. "
            "Please repair numba stack in the current environment."
        ) from exc

    try:
        from top2vec import Top2Vec
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "Cannot import Top2Vec. Install runtime dependencies for CTop2Vec, "
            "including 'top2vec' and 'torch'."
        ) from exc

    all_documents = list(train_texts) + list(test_texts)
    train_size = len(train_texts)

    ngram_vocab_args = parse_json_dict_arg(args.ngram_vocab_args, "--ngram_vocab_args")
    umap_args = parse_json_dict_arg(args.umap_args, "--umap_args")
    hdbscan_args = parse_json_dict_arg(args.hdbscan_args, "--hdbscan_args")

    tokenizer = (
        load_callable_from_spec(args.tokenizer, "--tokenizer")
        if args.tokenizer is not None
        else None
    )
    sentencizer = (
        load_callable_from_spec(args.sentencizer, "--sentencizer")
        if args.sentencizer is not None
        else None
    )

    if args.document_chunker_callable is not None:
        document_chunker: str | Callable[..., Any] = load_callable_from_spec(
            args.document_chunker_callable,
            "--document_chunker_callable",
        )
    else:
        document_chunker = args.document_chunker

    document_ids = maybe_load_document_ids(args.document_ids_file, len(all_documents))

    ignored_in_contextual = []
    if args.speed != "learn":
        ignored_in_contextual.append("speed")
    if args.use_corpus_file:
        ignored_in_contextual.append("use_corpus_file")
    if args.split_documents:
        ignored_in_contextual.append("split_documents")
    if args.embedding_batch_size != 32:
        ignored_in_contextual.append("embedding_batch_size")
    if args.embedding_model_path is not None:
        ignored_in_contextual.append("embedding_model_path")
    if args.document_chunker != "sequential":
        ignored_in_contextual.append("document_chunker")
    if args.document_chunker_callable is not None:
        ignored_in_contextual.append("document_chunker_callable")
    if args.chunk_length != 100:
        ignored_in_contextual.append("chunk_length")
    if args.max_num_chunks is not None:
        ignored_in_contextual.append("max_num_chunks")
    if args.chunk_overlap_ratio != 0.5:
        ignored_in_contextual.append("chunk_overlap_ratio")
    if args.chunk_len_coverage_ratio != 1.0:
        ignored_in_contextual.append("chunk_len_coverage_ratio")
    if args.sentencizer is not None:
        ignored_in_contextual.append("sentencizer")
    if not args.use_embedding_model_tokenizer:
        ignored_in_contextual.append("use_embedding_model_tokenizer")
    if ignored_in_contextual:
            log(
                "[WARN] In contextual_top2vec mode, upstream Top2Vec may ignore: "
                + ", ".join(ignored_in_contextual)
            )

    fit_start = time.perf_counter()
    stop_event = threading.Event()
    heartbeat_thread = None
    if args.heartbeat_interval_sec > 0:
        heartbeat_thread = threading.Thread(
            target=fit_heartbeat,
            args=(stop_event, fit_start, args.heartbeat_interval_sec),
            daemon=True,
        )
        heartbeat_thread.start()

    log("[stage] Fitting CTop2Vec model (this can take a long time on CPU)...")
    try:
        model = Top2Vec(
            documents=all_documents,
            contextual_top2vec=True,
            c_top2vec_smoothing_window=args.c_top2vec_smoothing_window,
            min_count=args.min_count,
            topic_merge_delta=args.topic_merge_delta,
            ngram_vocab=args.ngram_vocab,
            ngram_vocab_args=ngram_vocab_args,
            embedding_model=args.embedding_model,
            embedding_model_path=args.embedding_model_path,
            embedding_batch_size=args.embedding_batch_size,
            split_documents=args.split_documents,
            document_chunker=document_chunker,
            chunk_length=args.chunk_length,
            max_num_chunks=args.max_num_chunks,
            chunk_overlap_ratio=args.chunk_overlap_ratio,
            chunk_len_coverage_ratio=args.chunk_len_coverage_ratio,
            sentencizer=sentencizer,
            speed=args.speed,
            use_corpus_file=args.use_corpus_file,
            document_ids=document_ids,
            keep_documents=args.keep_documents,
            workers=args.workers,
            tokenizer=tokenizer,
            use_embedding_model_tokenizer=args.use_embedding_model_tokenizer,
            umap_args=umap_args,
            gpu_umap=args.gpu_umap,
            hdbscan_args=hdbscan_args,
            gpu_hdbscan=args.gpu_hdbscan,
            index_topics=args.index_topics,
            verbose=args.verbose,
        )
    finally:
        stop_event.set()
        if heartbeat_thread is not None and heartbeat_thread.is_alive():
            heartbeat_thread.join(timeout=1.0)
    log(f"[stage] CTop2Vec fit completed in {time.perf_counter() - fit_start:.1f}s")

    discovered_topics = int(model.get_num_topics())
    log(f"[stage] Topics discovered before reduction: {discovered_topics}")
    use_reduced_topics = False
    if args.num_topics > 0 and discovered_topics > args.num_topics:
        reduction_start = time.perf_counter()
        log(
            f"[stage] Starting hierarchical_topic_reduction: "
            f"{discovered_topics} -> {args.num_topics}"
        )
        model.hierarchical_topic_reduction(
            num_topics=args.num_topics,
            interval=args.topic_reduction_interval,
        )
        use_reduced_topics = True
        log(
            "[stage] hierarchical_topic_reduction completed in "
            f"{time.perf_counter() - reduction_start:.1f}s"
        )
    elif args.num_topics > 0 and discovered_topics < args.num_topics:
        log(
            f"[WARN] CTop2Vec discovered {discovered_topics} topics, "
            f"smaller than requested num_topics={args.num_topics}. "
            "Using discovered topics."
        )

    topic_export_start = time.perf_counter()
    log("[stage] Extracting topics and document-topic distribution...")
    topic_words, topic_word_scores, topic_nums = model.get_topics(
        num_topics=None,
        reduced=use_reduced_topics,
    )
    topic_words = np.asarray(topic_words, dtype=object)
    topic_word_scores = np.asarray(topic_word_scores, dtype=np.float32)
    topic_nums = np.asarray(topic_nums, dtype=np.int64)

    if use_reduced_topics and hasattr(model, "doc_topic_distribution_reduced"):
        theta_all = np.asarray(model.doc_topic_distribution_reduced, dtype=np.float32)
    else:
        theta_all = np.asarray(model.get_document_topic_distribution(), dtype=np.float32)
    log(f"[stage] Topic/theta extraction completed in {time.perf_counter() - topic_export_start:.1f}s")

    train_theta = np.asarray(theta_all[:train_size], dtype=np.float32)
    test_theta = np.asarray(theta_all[train_size:], dtype=np.float32)

    return (
        model,
        train_theta,
        test_theta,
        topic_words,
        topic_word_scores,
        topic_nums,
        use_reduced_topics,
    )


def run(args: argparse.Namespace) -> None:
    run_started_at = time.perf_counter()
    dataset_dir = get_dataset_dir(args.dataset, Path(args.data_root))
    dataset = load_dataset(
        dataset_dir,
        train_texts_file=args.train_texts_file,
        test_texts_file=args.test_texts_file,
        vocab_file=args.vocab_file,
    )
    apply_dataset_stability_defaults(args)
    report_accelerator(require_cuda=args.require_cuda)
    report_cuml_support(gpu_umap=args.gpu_umap, gpu_hdbscan=args.gpu_hdbscan)
    log(
        "[config] "
        f"embedding_model={args.embedding_model}, "
        f"min_count={args.min_count}, "
        f"c_top2vec_smoothing_window={args.c_top2vec_smoothing_window}, "
        "contextual_top2vec=True"
    )

    run_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(args.results_dir) / args.dataset / run_stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    log(f"Run directory: {run_dir}")
    save_config(args, run_dir)

    train_texts_for_fit, test_texts_for_fit = maybe_truncate_documents(
        dataset["train_texts"],
        dataset["test_texts"],
        max_doc_chars=args.max_doc_chars,
    )

    (
        model,
        train_theta,
        test_theta,
        topic_words,
        topic_word_scores,
        topic_nums,
        use_reduced_topics,
    ) = fit_ctop2vec(
        train_texts=train_texts_for_fit,
        test_texts=test_texts_for_fit,
        args=args,
    )

    post_fit_start = time.perf_counter()
    log("[stage] Saving topic artifacts...")
    beta = build_beta(topic_words, topic_word_scores, dataset["vocab"])
    np.save(run_dir / "beta.npy", beta)
    save_theta(train_theta, test_theta, run_dir)

    top_words_10 = save_top_words(topic_words, run_dir, topk=10)
    top_words_15 = save_top_words(topic_words, run_dir, topk=15)
    top_words_20 = save_top_words(topic_words, run_dir, topk=20)
    top_words_25 = save_top_words(topic_words, run_dir, topk=25)
    log(f"[stage] Topic artifacts saved in {time.perf_counter() - post_fit_start:.1f}s")

    train_theta_argmax = np.argmax(train_theta, axis=1)
    test_theta_argmax = np.argmax(test_theta, axis=1)
    unique_train, counts_train = np.unique(train_theta_argmax, return_counts=True)
    unique_test, counts_test = np.unique(test_theta_argmax, return_counts=True)
    log(f"train theta argmax: {(unique_train, counts_train)}")
    log(f"test theta argmax: {(unique_test, counts_test)}")

    metrics: Dict[str, float] = {
        "num_topics_effective": float(train_theta.shape[1]),
        "num_topics_requested": float(args.num_topics),
        "used_reduced_topics": float(1 if use_reduced_topics else 0),
    }

    td_15 = compute_topic_diversity(top_words_15)
    metrics["TD_15"] = float(td_15)
    log(f"TD_15: {td_15:.5f}")

    train_labels = dataset["train_labels"]
    test_labels = dataset["test_labels"]
    if train_labels is not None and test_labels is not None:
        clustering_start = time.perf_counter()
        log("[stage] Running clustering metrics...")
        clustering_results = evaluate_clustering(test_theta, test_labels)
        metrics["NMI"] = float(clustering_results["NMI"])
        metrics["Purity"] = float(clustering_results["Purity"])
        metrics["InversePurity"] = float(clustering_results["InversePurity"])
        metrics["HarmonicPurity"] = float(clustering_results["HarmonicPurity"])
        metrics["ARI"] = float(clustering_results["ARI"])

        log(f"[stage] Clustering metrics done in {time.perf_counter() - clustering_start:.1f}s")

        classification_start = time.perf_counter()
        log("[stage] Running SVM classification metrics...")
        classification_results = evaluate_classification(
            train_theta,
            test_theta,
            train_labels,
            test_labels,
            tune=args.tune_SVM,
        )
        metrics["Accuracy"] = float(classification_results["acc"])
        metrics["MacroF1"] = float(classification_results["macro-F1"])

        log(f"[stage] SVM classification done in {time.perf_counter() - classification_start:.1f}s")
        log(f"NMI: {metrics['NMI']}")
        log(f"Purity: {metrics['Purity']}")
        log(f"InversePurity: {metrics['InversePurity']}")
        log(f"HarmonicPurity: {metrics['HarmonicPurity']}")
        log(f"ARI: {metrics['ARI']}")
        log(f"Accuracy: {metrics['Accuracy']}")
        log(f"Macro-f1: {metrics['MacroF1']}")

    if args.enable_llm_eval:
        try:
            llm_rst = maybe_run_llm_eval(
                top_words_15=top_words_15,
                llm_model=args.dpo_llm_model,
                out_dir=run_dir,
            )
            if llm_rst is not None:
                llm_scores, llm_mean = llm_rst
                metrics["LLM_eval_mean"] = float(llm_mean)
                log(f"LLM_eval_mean: {llm_mean:.5f}")
                with (run_dir / "llm_scores.json").open("w", encoding="utf-8") as f:
                    json.dump({"scores": llm_scores, "mean": llm_mean}, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            log(f"LLM eval failed: {exc}")
    else:
        log("[skip] LLM eval disabled. Use --enable_llm_eval to compute LLM scores.")

    try:
        tc_rst = maybe_run_topic_coherence(run_dir / "top_words_15.txt", tc_metric="C_V")
        if tc_rst is not None:
            tc_scores, tc_mean = tc_rst
            metrics["TC_wikipedia_llm_itl"] = float(tc_mean)
            log(f"TC_wikipedia_llm_itl: {tc_mean:.5f}")
            with (run_dir / "tc_wiki_scores.json").open("w", encoding="utf-8") as f:
                json.dump({"scores": tc_scores, "mean": tc_mean}, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        log(f"TC_wikipedia_llm_itl failed: {exc}")

    try:
        npmi_rst = maybe_run_topic_coherence(run_dir / "top_words_15.txt", tc_metric="NPMI")
        if npmi_rst is not None:
            npmi_scores, npmi_mean = npmi_rst
            metrics["NPMI_wiki"] = float(npmi_mean)
            log(f"NPMI_wiki: {npmi_mean:.5f}")
            with (run_dir / "npmi_wiki_scores.json").open("w", encoding="utf-8") as f:
                json.dump({"scores": npmi_scores, "mean": npmi_mean}, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        log(f"NPMI_wiki failed: {exc}")

    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    np.save(run_dir / "topic_nums.npy", topic_nums)
    np.save(run_dir / "topic_word_scores.npy", topic_word_scores)
    np.save(run_dir / "topic_words.npy", topic_words)

    _ = model  # keep explicit handle for debugging session parity
    _ = top_words_10, top_words_20, top_words_25
    log(f"Run directory: {run_dir}")
    log(f"[stage] Total runtime: {time.perf_counter() - run_started_at:.1f}s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CTop2Vec baseline runner")
    parser.add_argument("--dataset", type=str, default="20NG")
    parser.add_argument("--data_root", type=str, default=str(PROJECT_ROOT / "datasets"))
    parser.add_argument("--results_dir", type=str, default=str(PROJECT_ROOT / "results" / "Ctop2Vec"))
    parser.add_argument("--train_texts_file", type=str, default="train_texts.txt")
    parser.add_argument("--test_texts_file", type=str, default="test_texts.txt")
    parser.add_argument("--vocab_file", type=str, default="vocab.txt")

    parser.add_argument("--num_topics", type=int, default=50)
    parser.add_argument("--embedding_model", type=str, default="all-mpnet-base-v2")
    parser.add_argument("--embedding_model_path", type=str, default=None)
    parser.add_argument("--min_count", type=int, default=50)
    parser.add_argument("--topic_merge_delta", type=float, default=0.1)
    parser.add_argument("--ngram_vocab", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--ngram_vocab_args",
        type=str,
        default=None,
        help="JSON object string for Top2Vec ngram_vocab_args.",
    )
    parser.add_argument("--embedding_batch_size", type=int, default=32)
    parser.add_argument("--split_documents", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--document_chunker", type=str, default="sequential")
    parser.add_argument("--document_chunker_callable", type=str, default=None)
    parser.add_argument("--chunk_length", type=int, default=100)
    parser.add_argument("--max_num_chunks", type=int, default=None)
    parser.add_argument("--chunk_overlap_ratio", type=float, default=0.5)
    parser.add_argument("--chunk_len_coverage_ratio", type=float, default=1.0)
    parser.add_argument(
        "--sentencizer",
        type=str,
        default=None,
        help="Callable spec package.module:function for sentencizer.",
    )
    parser.add_argument(
        "--speed",
        type=str,
        default="learn",
        choices=["fast-learn", "learn", "deep-learn", "test-learn"],
    )
    parser.add_argument("--use_corpus_file", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--document_ids_file", type=str, default=None)
    parser.add_argument("--c_top2vec_smoothing_window", type=int, default=3)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Callable spec package.module:function for tokenizer.",
    )
    parser.add_argument(
        "--use_embedding_model_tokenizer",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--umap_args",
        type=str,
        default=None,
        help="JSON object string passed to Top2Vec umap_args.",
    )
    parser.add_argument("--topic_reduction_interval", type=int, default=None)
    parser.add_argument(
        "--hdbscan_args",
        type=str,
        default=None,
        help="JSON object string passed to Top2Vec hdbscan_args.",
    )
    parser.add_argument("--keep_documents", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--index_topics", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--require_cuda",
        action="store_true",
        default=False,
        help="Fail fast if CUDA is unavailable.",
    )
    parser.add_argument(
        "--gpu_umap",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use cuML UMAP if available (Top2Vec built-in option).",
    )
    parser.add_argument(
        "--gpu_hdbscan",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use cuML HDBSCAN if available (Top2Vec built-in option).",
    )
    parser.add_argument(
        "--auto_20ng_safety",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply conservative defaults for 20NG to avoid long-doc stalls.",
    )
    parser.add_argument(
        "--max_doc_chars",
        type=int,
        default=None,
        help="Optional hard cap for document length (characters) before CTop2Vec.",
    )
    parser.add_argument(
        "--heartbeat_interval_sec",
        type=int,
        default=60,
        help="Print heartbeat during model.fit every N seconds. Set 0 to disable.",
    )

    parser.add_argument("--tune_SVM", action="store_true", default=False)
    parser.add_argument("--enable_llm_eval", action="store_true", default=False)
    parser.add_argument("--dpo_llm_model", type=str, default="gpt-4o")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
