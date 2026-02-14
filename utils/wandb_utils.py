import os


def build_wandb_metrics(metrics, eval_tag=None):
    prefix = f"{eval_tag}/" if eval_tag else ""
    return {f"{prefix}{k}": v for k, v in metrics.items()}


def load_dotenv_if_available(env_path=None):
    try:
        from dotenv import load_dotenv
    except Exception:
        return

    if env_path is None:
        env_path = os.path.join(os.getcwd(), ".env")

    if os.path.isfile(env_path):
        load_dotenv(env_path)
