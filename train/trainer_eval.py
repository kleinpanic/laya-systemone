"""Score Laya logits and write the proof bound to a saved training checkpoint."""

import argparse
import collections
import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import torch
from laya.common import QTYPES

TYPE_NAMES = {index: name for name, index in QTYPES.items()}


def quality(items, logits, temperatures):
    """Accuracy and expected calibration error (15 bins on the top probability) per question type."""
    report = {}
    for qtype, name in TYPE_NAMES.items():
        rows = [(item, row) for item, row in zip(items, logits, strict=True) if item["qtype"] == qtype]
        if not rows:
            continue
        correct, bins = 0, [[0, 0.0, 0] for _ in range(15)]
        for item, row in rows:
            probabilities = _probabilities(item, row, temperatures)
            confidence, choice = probabilities.max(-1)
            hit = int(choice.item() == item["label"])
            correct += hit
            slot = bins[min(14, int(confidence.item() * 15))]
            slot[0] += 1
            slot[1] += confidence.item()
            slot[2] += hit
        ece = sum(abs(total / count - hits / count) * count for count, total, hits in bins if count) / len(rows)
        report[name] = {"n": len(rows), "accuracy": round(correct / len(rows), 4), "ece": round(ece, 4)}
    return report


def _probabilities(item, logits, temperatures):
    return torch.softmax(logits / temperatures[item["qtype"]], -1)


def grouped_quality(quality_items, logits, temperatures, field):
    buckets = collections.defaultdict(lambda: ([], []))
    for item, row in zip(quality_items, logits, strict=True):
        group_items, group_logits = buckets[item[field]]
        group_items.append(item)
        group_logits.append(row)
    return {key: quality(*rows, temperatures) for key, rows in sorted(buckets.items())}


def dev_score(items, logits):
    """Macro-averaged balanced accuracy across task families so q_<hex> micro-questions count once per family."""
    recall = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    hits = []
    for item, row in zip(items, logits, strict=True):
        correct = row.argmax().item() == item["label"]
        family = item.get("family", "unknown")
        recall[family][item["question"]][item["labels"][item["label"]]].append(correct)
        hits.append(correct)
    per_family = {}
    all_questions = []
    for family, questions in sorted(recall.items()):
        q_scores = [mean(mean(outcomes) for outcomes in labels.values()) for labels in questions.values()]
        per_family[family] = round(mean(q_scores), 6)
        all_questions.extend(q_scores)
    return {
        "balanced_accuracy": mean(per_family.values()),
        "question_balanced_accuracy": mean(all_questions),
        "per_family": per_family,
        "accuracy": mean(hits),
    }


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _ordered_reference_answers(rows, items, logits, temperatures):
    indexed = {}
    for item, row in zip(items, logits, strict=True):
        probabilities = _probabilities(item, row, temperatures)
        values = dict(zip(item["labels"], (round(value, 6) for value in probabilities.tolist()), strict=True))
        label = item["labels"][probabilities.argmax().item()]
        indexed[item["id"], item["question"]] = {"label": label, "probabilities": values}
    for row in rows:
        yield {
            "id": row["id"],
            "answers": {qid: indexed.get((row["id"], qid), {"error": "options_cut"}) for qid in row["gold"]},
        }


def write_reference(output, set_sha256, rows, items, logits, temperatures, cfg, device):
    predictions = output / "reference-predictions.jsonl"
    answers = _ordered_reference_answers(rows, items, logits, temperatures)
    with predictions.open("x", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in answers)
    receipt = {
        "schema": "laya-reference/1",
        "set": {"sha256": set_sha256, "rows": len(rows), "decisions": sum(len(row["gold"]) for row in rows)},
        "weights_sha256": file_sha256(output / "model.safetensors"),
        "config_sha256": file_sha256(output / "rl_agent_config.json"),
        "predictions": {"file": predictions.name, "sha256": file_sha256(predictions), "rows": len(rows)},
        "settings": {name: cfg[name] for name in ("max_len", "head_max_len")},
        "versions": {name: version(name) for name in ("laya", "torch", "transformers")},
        "device": str(device),
    }
    path = output / "reference-receipt.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return file_sha256(path)


def parse_seed_list(value):
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds or len(seeds) != len(set(seeds)):
        raise argparse.ArgumentTypeError("seeds must be a comma-separated list of distinct integers")
    return seeds


def _metric_summary(values):
    if not values:
        return None
    avg = sum(values) / len(values)
    var = sum((v - avg) ** 2 for v in values) / len(values)
    return {"mean": round(avg, 6), "std": round(math.sqrt(var), 6), "values": [round(v, 6) for v in values]}


def run_multi_seed(args, seeds, train_fn):
    """Run train_fn once per seed under <output_dir>/seed-<seed> and write multi-seed-summary.json."""
    root = Path(args.output_dir)
    if root.exists():
        raise FileExistsError(f"{root} exists; a run never overwrites a checkpoint")
    root.mkdir(parents=True)
    receipts, by_type = [], {}
    for seed in seeds:
        run_args = argparse.Namespace(**vars(args) | {"seed": seed, "output_dir": str(root / f"seed-{seed}")})
        receipt = train_fn(run_args)
        receipts.append({"seed": seed, "output_dir": run_args.output_dir, "cal_calibrated": receipt["cal_calibrated"]})
        for qtype, metrics in receipt["cal_calibrated"].items():
            by_type.setdefault(qtype, {"accuracy": [], "ece": []})
            by_type[qtype]["accuracy"].append(metrics["accuracy"])
            by_type[qtype]["ece"].append(metrics["ece"])
    summary = {
        "schema": "laya-multi-seed-summary/1",
        "seeds": list(seeds),
        "runs": receipts,
        "cal_summary": {
            qtype: {"accuracy": _metric_summary(vals["accuracy"]), "ece": _metric_summary(vals["ece"])}
            for qtype, vals in sorted(by_type.items())
        },
    }
    (root / "multi-seed-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
