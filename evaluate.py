import numpy as np
import evaluations

from utils.wandb_utils import build_wandb_metrics


def evaluate(args, trainer, dataset, train_theta, test_theta, current_run_dir, logger, wandb=None, read_labels=True, eval_tag=None):
    metrics = {}

    if eval_tag:
        print(f"[EVAL] {eval_tag}")
        logger.info(f"[EVAL] {eval_tag}")

    trainer.save_top_words(dataset.vocab, 10, current_run_dir)
    top_words_15 = trainer.save_top_words(dataset.vocab, 15, current_run_dir)
    trainer.save_top_words(dataset.vocab, 20, current_run_dir)
    trainer.save_top_words(dataset.vocab, 25, current_run_dir)

    train_theta_argmax = train_theta.argmax(axis=1)
    unique_elements, counts = np.unique(train_theta_argmax, return_counts=True)
    print(f"train theta argmax: {unique_elements, counts}")
    logger.info(f"train theta argmax: {unique_elements, counts}")

    test_theta_argmax = test_theta.argmax(axis=1)
    unique_elements, counts = np.unique(test_theta_argmax, return_counts=True)
    print(f"test theta argmax: {unique_elements, counts}")
    logger.info(f"test theta argmax: {unique_elements, counts}")

    td_15 = evaluations.compute_topic_diversity(top_words_15, _type="TD")
    print(f"TD_15: {td_15:.5f}")
    logger.info(f"TD_15: {td_15:.5f}")
    metrics["TD_15"] = td_15

    if read_labels:
        clustering_results = evaluations.evaluate_clustering(test_theta, dataset.test_labels)
        print(f"NMI: " , clustering_results['NMI'])
        print(f"Purity: " , clustering_results['Purity'])
        logger.info(f"NMI: {clustering_results['NMI']}")
        logger.info(f"Purity: {clustering_results['Purity']}")
        metrics["NMI"] = clustering_results['NMI']
        metrics["Purity"] = clustering_results['Purity']

    if read_labels:
        classification_results = evaluations.evaluate_classification(
            train_theta, test_theta, dataset.train_labels, dataset.test_labels, tune=args.tune_SVM
        )
        print(f"Accuracy: " , classification_results['acc'])
        logger.info(f"Accuracy: {classification_results['acc']}")
        print(f"Macro-f1", classification_results['macro-F1'])
        logger.info(f"Macro-f1: {classification_results['macro-F1']}")
        metrics["Accuracy"] = classification_results['acc']
        metrics["Macro-f1"] = classification_results['macro-F1']

    tc_train_list, tc_train = evaluations.compute_topic_coherence(
        dataset.train_texts, dataset.vocab, top_words_15, cv_type='c_v'
    )
    print(f"TC_train: {tc_train:.5f}")
    logger.info(f"TC_train: {tc_train:.5f}")
    logger.info(f"TC_train list: {tc_train_list}")
    metrics["TC_train"] = tc_train

    if getattr(args, "enable_llm_eval", True):
        llm_scores, llm_mean = evaluations.llm_eval(
            top_words_15, llm_model=args.dpo_llm_model, out_dir=current_run_dir, resume=True
        )
        print(f"LLM_eval_mean: {llm_mean:.5f}")
        logger.info(f"LLM_eval_mean: {llm_mean:.5f}")
        logger.info(f"LLM_eval_scores: {llm_scores}")
        metrics["LLM_eval_mean"] = llm_mean

    if wandb is not None:
        wandb.log(build_wandb_metrics(metrics, eval_tag))
