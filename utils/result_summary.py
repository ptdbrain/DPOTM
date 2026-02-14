import os
import re


_METRIC_MAP = {
    "TD_15": "TD15",
    "NMI": "NMI",
    "PURITY": "PURITY",
    "ACCURACY": "ACCURACY",
    "MACRO-F1": "MACRO_-F1",
    "TC_TRAIN": "TC_TRAIN",
}

_METRIC_ORDER = [
    "TD15",
    "NMI",
    "PURITY",
    "ACCURACY",
    "MACRO_-F1",
    "TC_TRAIN",
]


def _parse_eval_tag(line):
    match = re.search(r"\[EVAL\]\s+([A-Z_]+)", line)
    if not match:
        return None
    return match.group(1).strip()


def _extract_value(line, label):
    pattern = r"\b" + re.escape(label) + r"\b:\s*([0-9]+(?:\.[0-9]+)?)"
    match = re.search(pattern, line, flags=re.IGNORECASE)
    if not match:
        return None
    return match.group(1)


def parse_log_metrics(log_text, target_tag):
    metrics = {}
    current_tag = None
    for line in log_text.splitlines():
        tag = _parse_eval_tag(line)
        if tag:
            current_tag = tag
            continue
        if current_tag != target_tag:
            continue

        for log_label, output_label in _METRIC_MAP.items():
            value = _extract_value(line, log_label)
            if value is not None:
                metrics[output_label] = value
    return metrics


def _format_line(left, right, width=60):
    return f"{left:<{width}}{right}".rstrip()


def _extract_dataset_name(config_text):
    if not config_text:
        return None
    for line in config_text.splitlines():
        if line.lower().startswith("dataset:"):
            value = line.split(":", 1)[1].strip()
            return value or None
    return None


def format_ketqua(base_metrics, finetuned_metrics, config_text):
    lines = []
    lines.append(_format_line("BASE", "FINETUNED"))
    dataset_name = _extract_dataset_name(config_text)
    if dataset_name:
        lines.append(f"DATASET: {dataset_name}")
    for label in _METRIC_ORDER:
        left = f"{label}:"
        right = f"{label}:"
        if label in base_metrics:
            left = f"{label}: {base_metrics[label]}"
        if label in finetuned_metrics:
            right = f"{label}: {finetuned_metrics[label]}"
        lines.append(_format_line(left, right))

    lines.append('CONFIG: "')
    if config_text:
        lines.extend(config_text.splitlines())
    lines.append('"')
    return "\n".join(lines) + "\n"


def write_ketqua(log_path, config_path, out_path, base_tag="BASE", finetuned_tag="FINAL"):
    with open(log_path, "r", encoding="utf-8") as f:
        log_text = f.read()

    base_metrics = parse_log_metrics(log_text, base_tag)
    finetuned_metrics = parse_log_metrics(log_text, finetuned_tag)

    config_text = ""
    if config_path and os.path.isfile(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config_text = f.read().rstrip("\n")

    content = format_ketqua(base_metrics, finetuned_metrics, config_text)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)
