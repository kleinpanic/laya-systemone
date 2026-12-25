"""Full fine-tune of a Laya checkpoint on typed cases with the official laya.train loop, then temperatures on unseen rows.

The epoch loop, losses, option shuffling and gradient accumulation are laya.train.train_model (laya 0.6.0,
docs/finetune.md: "train_model and calibration_records are the two halves finetune is built from"). This wrapper
adds what the official finetune() does not: calibration rows from their own file (the corpus keeps a paraphrase
group inside one split, so a random slice of the training file would leak), best-epoch selection on chosen sources,
repeated sources, per-question receipts and a frozen reference set.
"""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from laya.agent import _cpu_amp_dtype, _cuda_amp_dtype, _fix_tokenizer_config, _load_tokenizer
from laya.calibrate import fit_abstention_thresholds, fit_temperature_map
from laya.common import QTYPES, TEMP_MAX, TEMP_MIN, build_model, clamp_temperature, state_room
from laya.train import (
    LOSSES,
    TrainConfig,
    calibration_records,
    encode_state,
    make_item,
    target_from_gold,
    to_internal,
    train_model,
)
from safetensors.torch import load_file, save_file
from rows import options, read_jsonl
from trainer_eval import (
    TYPE_NAMES,
    dev_score,
    file_sha256,
    grouped_quality,
    parse_seed_list,
    quality,
    run_multi_seed,
    write_reference,
)


def _conversation_ids(tok, ids, q, cfg):
    # Inference keeps the end of a conversation (Agent.predict: truncate_left for list states); laya.train keeps
    # the start. Hand train_model the tokens inference would keep.
    room = state_room(tok, q, cfg["max_len"], cfg["head_max_len"])
    return ids if len(ids) <= room else ids[len(ids) - room :]


def _check_gold(row, name, question, gold):
    labels = options(question)
    probabilities = gold["probabilities"]
    values = [probabilities.get(label) for label in labels]
    complete = set(probabilities) == set(labels) and all(
        type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in values
    )
    if not complete or abs(sum(values) - 1) > 1e-6:
        raise ValueError(f"case {row.get('id')!r}: gold {name} must give every option a finite share summing to 1")
    # laya.train drops option_order and scores in canonical order, while inference permutes by it.
    if "option_order" in question:
        raise ValueError(f"case {row.get('id')!r}: question {name} sets option_order, which training would ignore")
    return labels


def training_items(tok, cfg, rows):
    """One laya.train item per gold answer, carrying its case, question and source. Returns (items, skipped)."""
    items, skipped = [], {}
    for row in rows:
        if not isinstance(row["gold"], dict):
            raise ValueError(f"case {row.get('id')!r}: gold must be an object")
        if not row["gold"]:
            continue
        conversation = isinstance(row["state"], list)
        ids = encode_state(tok, row["state"], 10**9 if conversation else cfg["max_len"])
        for name, gold in row["gold"].items():
            question = row["questions"][name]
            labels = _check_gold(row, name, question, gold)
            q = to_internal(name, question)
            target = target_from_gold(q, gold)
            state_ids = _conversation_ids(tok, ids, q, cfg) if conversation else ids
            item, reason = make_item(tok, q, target, state_ids, cfg["head_max_len"], cfg["max_len"])
            if item is None:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            items.append(
                item
                | {
                    "id": row.get("id"),
                    "question": name,
                    "labels": labels,
                    "source": row.get("source", "unknown"),
                    "family": row.get("family", "unknown"),
                    "label": target.index(max(target)),
                }
            )
    return items, skipped


def option_logits(model, items, device, tok, cfg):
    records = calibration_records(model, tok, items, device, cfg["max_len"], cfg["head_max_len"])
    return [torch.as_tensor(logits, dtype=torch.float32) for _qtype, logits, _target, _k in records]


def fit_temperature(pairs):
    """`pairs` are (logits, label index). The fit is against the label, since a threshold gates on correctness."""
    if len(pairs) < 10:
        return 1.0
    width = max(len(logits) for logits, _label in pairs)
    padded = torch.full((len(pairs), width), -1e4)
    for row, (logits, _label) in enumerate(pairs):
        padded[row, : len(logits)] = logits
    labels = torch.tensor([label for _logits, label in pairs])
    log_temperature = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=100)

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(padded / log_temperature.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.exp().item())


def _source_list(value):
    names = value.split(",")
    if any(not name or name not in {"synthetic", "public"} for name in names):
        raise argparse.ArgumentTypeError("sources must be a comma-separated list from synthetic,public")
    if len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("sources must be listed once")
    return names


def _type_list(value):
    names = value.split(",")
    if any(name not in QTYPES for name in names) or len(names) != len(set(names)):
        raise argparse.ArgumentTypeError(f"question types must be listed once from {sorted(QTYPES)}")
    return names


def _selected_rows(args, cal_items):
    indices = [index for index, item in enumerate(cal_items) if item["source"] in args.select_sources]
    if args.select_sources and not indices:
        raise ValueError("trainer_no_selection: no calibration item from the selected sources")
    return indices


def _repeat_items(args, train_items):
    if args.repeat < 1:
        raise ValueError("repeat must be at least 1")
    repeated = [item for item in train_items if item["source"] in args.repeat_sources]
    return [*train_items, *(repeated * (args.repeat - 1))], len(repeated)


def _reference_rows(path):
    payload = Path(path).read_bytes()
    rows = [json.loads(line.decode("utf-8")) for line in payload.splitlines() if line.strip()]
    if not rows or any(row.get("source") != "public" for row in rows):
        raise ValueError("reference set must contain public cases")
    return rows, hashlib.sha256(payload).hexdigest()


def _check_reference(rows, prior):
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError("reference set has repeated ids")
    groups = {row.get("group", row["id"]) for row in rows}
    if ids & {row.get("id") for row in prior} or groups & {row.get("group", row.get("id")) for row in prior}:
        raise ValueError("reference set shares an id or a group with train or cal")


def _prepare_reference(path, train_rows, cal_rows, tok, cfg):
    if path is None:
        return None
    # Read and encode the frozen set before loading the model or starting an epoch.
    rows, set_sha256 = _reference_rows(path)
    _check_reference(rows, [*train_rows, *cal_rows])
    items, _skipped = training_items(tok, cfg, rows)
    return rows, set_sha256, items


def _reference_receipt(out, model, tok, cfg, reference, temperatures, device):
    # Read the serialized fp16 checkpoint so the stored answers describe its bytes.
    model.load_state_dict(load_file(str(out / "model.safetensors")), strict=True)
    rows, set_sha256, items = reference
    if device.type == "cuda":
        dtype = torch.float16
        if torch.cuda.get_device_capability(device)[0] >= 8:
            dtype = _cuda_amp_dtype(cfg.get("amp_dtype", "fp16"))
    else:
        dtype = _cpu_amp_dtype()
    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
        logits = option_logits(model, items, device, tok, cfg)
    return write_reference(out, set_sha256, rows, items, logits, temperatures, cfg, device)


def _separate(train_rows, cal_rows):
    shared = {row.get("group", row.get("id")) for row in train_rows} & {
        row.get("group", row.get("id")) for row in cal_rows
    }
    if shared - {None}:
        raise ValueError(f"train and cal share {len(shared)} groups, for example {sorted(shared - {None})[0]!r}")


def _checkpoint_inputs(args):
    model_dir = Path(args.model_dir)
    if not (model_dir / "tokenizer").is_dir():
        # Upstream reads a path that is no directory as a hub id and downloads a tokenizer at no pinned revision.
        raise FileNotFoundError(f"{model_dir} holds no tokenizer directory; start from a complete checkpoint")
    _fix_tokenizer_config(str(model_dir))
    cfg = json.loads((model_dir / "rl_agent_config.json").read_text())
    if cfg.get("option_layout") not in (None, "sequential"):
        raise ValueError(f"option layout {cfg['option_layout']!r} is not served by the pinned laya")
    cfg.update(max_len=args.max_len, head_max_len=args.head_max_len, max_tokens_per_batch=4096)
    tok = _load_tokenizer(str(model_dir / "tokenizer"), cfg)
    return cfg, tok


def load(args, amp, prepared=None):
    cfg, tok = _checkpoint_inputs(args) if prepared is None else prepared
    model_dir = Path(args.model_dir)
    model = build_model(cfg | {"gradient_checkpointing": amp}, encoder_dir=str(model_dir / "encoder"))
    model.load_state_dict(load_file(str(model_dir / "model.safetensors")), strict=True)
    return cfg, tok, model.float()


def train_config(args):
    config = TrainConfig(
        epochs=args.epochs,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        encoder_lr=args.encoder_lr,
        head_lr=args.head_lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        label_smoothing=args.label_smoothing,
        loss=args.loss,
        shuffle_options=tuple(args.shuffle_options),
        seed=args.seed,
        max_len=args.max_len,
        head_max_len=args.head_max_len,
        log_every=0,
    )
    config.validate()
    return config


def _record_dev_epoch(dev_indices, cal_items, cal_logits, epoch, model, per_epoch, best):
    score = dev_score([cal_items[index] for index in dev_indices], [cal_logits[index] for index in dev_indices])
    per_epoch.append({"epoch": epoch, **score})
    if best is not None and score["balanced_accuracy"] <= best[0]:
        return best
    current = model.state_dict()
    if best is None:
        state = {name: tensor.detach().to(device="cpu", copy=True) for name, tensor in current.items()}
    else:
        state = best[2]
        for name, tensor in current.items():
            state[name].copy_(tensor.detach())
    return score["balanced_accuracy"], epoch, state, cal_logits


def _per_question(items, logits):
    hits = {}
    for item, row in zip(items, logits, strict=True):
        hits.setdefault(item["question"], []).append(row.argmax().item() == item["label"])
    return {name: [sum(outcomes), len(outcomes)] for name, outcomes in sorted(hits.items())}


def fit(model, train_items, cal_items, args, device, dev_indices, tok, cfg):
    """Return the training curve and calibration logits for the selected checkpoint."""
    epochs, per_epoch, state = [], [], {}

    def on_epoch_end(epoch, loss):
        cal_logits = option_logits(model, cal_items, device, tok, cfg)
        state["logits"] = cal_logits
        epochs.append(
            {
                "loss": round(loss, 4),
                "cal": quality(cal_items, cal_logits, [1.0, 1.0, 1.0]),
                "cal_by_question": _per_question(cal_items, cal_logits),
            }
        )
        if dev_indices:
            state["best"] = _record_dev_epoch(
                dev_indices, cal_items, cal_logits, epoch + 1, model, per_epoch, state.get("best")
            )
        print(
            f"epoch {epoch + 1}/{args.epochs}",
            json.dumps({"loss": epochs[-1]["loss"], "cal": epochs[-1]["cal"]}),
            flush=True,
        )
        model.train()

    train_model(
        model,
        tok,
        train_items,
        train_config(args),
        device,
        cfg["max_len"],
        cfg["head_max_len"],
        on_epoch_end=on_epoch_end,
    )
    if state.get("best") is None:
        return epochs, state["logits"], None
    _, selected_epoch, weights, selected_logits = state["best"]
    model.load_state_dict(weights, strict=True)
    # Fit the shipped temperatures on all calibration rows from this checkpoint's epoch.
    return (
        epochs,
        selected_logits,
        {
            "sources": args.select_sources,
            "metric": "macro_family_balanced_accuracy",
            "per_epoch": per_epoch,
            "selected_epoch": selected_epoch,
            "dev_items": len(dev_indices),
        },
    )


def calibrate(cal_items, cal_logits, *, temp_min=TEMP_MIN):
    """Returns (shipped, fitted). Defaults to laya's loader TEMP_MIN clamp; callers may override temp_min.
    The loss is convex in 1/T, so clamping the unbounded optimum gives the best temperature inside the bound."""
    if not 0 < temp_min <= TEMP_MAX:
        raise ValueError(f"temp_min must be in (0, {TEMP_MAX}]")
    fitted = [1.0, 1.0, 1.0]
    for qtype in TYPE_NAMES:
        pairs = [
            (row, item["label"]) for item, row in zip(cal_items, cal_logits, strict=True) if item["qtype"] == qtype
        ]
        fitted[qtype] = fit_temperature(pairs)
    return [clamp_temperature(value, temp_min, TEMP_MAX) for value in fitted], fitted


def official_calibration(cal_items, cal_logits):
    """laya.train's per-bucket temperatures and abstention thresholds, recorded for a later serving upgrade.

    The checkpoint ships per-type scalars only: the served laya reads bucket keys of its own version."""
    records = [
        (item["qtype"], logits.numpy(), item["target"], item["k"])
        for item, logits in zip(cal_items, cal_logits, strict=True)
    ]
    fitted = fit_temperature_map(records)
    try:
        thresholds = fit_abstention_thresholds(
            records, temperature=fitted["temperature"], temperature_by_options=fitted["temperature_by_options"]
        )
    except ValueError as error:
        thresholds = {"error": str(error)}
    return {
        "temperature": fitted["temperature"],
        "temperature_by_options": fitted["temperature_by_options"],
        "abstention_thresholds": thresholds,
    }


def _training_meta(inputs, settings, device_name, items, epochs, temperatures):
    return {
        "schema": "laya-training-meta/1",
        "loop": "laya.train.train_model",
        "laya": __import__("laya").__version__,
        "inputs": inputs,
        "settings": settings,
        "device": device_name,
        "items": items,
        "epochs": epochs,
        "temperature": temperatures,
    }


def save(out, model, tok, cfg, temperatures, official=None, training_meta=None):
    out.mkdir(parents=True)
    state = {name: value.half().contiguous().cpu() for name, value in model.state_dict().items()}
    save_file(state, str(out / "model.safetensors"))
    model.encoder.config.save_pretrained(str(out / "encoder"))
    tok.save_pretrained(str(out / "tokenizer"))
    # Strip temperature_by_options (laya 0.3.24) and any inherited parent `training` block.
    saved = {name: value for name, value in cfg.items() if name not in ("temperature_by_options", "training")}
    saved |= {"fine_tuned": True, "temperature": temperatures}
    if official is not None:
        if official.get("temperature_by_options"):
            saved["temperature_by_options"] = official["temperature_by_options"]
        thresholds = official.get("abstention_thresholds")
        if isinstance(thresholds, dict) and "error" not in thresholds:
            saved["abstention_thresholds"] = thresholds
    if training_meta is not None:
        saved["training"] = training_meta
    (out / "rl_agent_config.json").write_text(json.dumps(saved, indent=2))


def _bind_training_result(receipt, selection, reference, out, model, tok, cfg, temperatures, device):
    if selection is not None:
        receipt["selection"] = selection
    if reference is not None:
        receipt["output"]["reference_receipt_sha256"] = _reference_receipt(
            out, model, tok, cfg, reference, temperatures, device
        )


SETTINGS = (
    "epochs",
    "seed",
    "micro_batch",
    "grad_accum",
    "encoder_lr",
    "head_lr",
    "min_lr",
    "weight_decay",
    "grad_clip",
    "label_smoothing",
    "temp_min",
    "write_official_calibration",
    "loss",
    "shuffle_options",
    "max_len",
    "head_max_len",
    "select_sources",
    "repeat_sources",
    "repeat",
)


def _output_hashes(out):
    return {
        "model_sha256": file_sha256(out / "model.safetensors"),
        "config_sha256": file_sha256(out / "rl_agent_config.json"),
        "assets_sha256": {
            name: file_sha256(out / name)
            for name in ("encoder/config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json")
        },
    }


def train(args):
    started = time.time()
    out, model_dir = Path(args.output_dir), Path(args.model_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists; a run never overwrites a checkpoint")
    if args.epochs < 1:
        raise ValueError("epochs must be at least 1")
    train_config(args)
    device = torch.device(args.device)
    amp = device.type == "cuda"
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    train_rows, cal_rows = read_jsonl(args.train), read_jsonl(args.cal)
    _separate(train_rows, cal_rows)
    cfg, tok = _checkpoint_inputs(args)
    train_items, train_skipped = training_items(tok, cfg, train_rows)
    cal_items, cal_skipped = training_items(tok, cfg, cal_rows)
    dev_indices = _selected_rows(args, cal_items)
    if not train_items or not cal_items:
        raise ValueError("train and cal must each produce at least one item")
    reference = _prepare_reference(args.reference_set, train_rows, cal_rows, tok, cfg)
    del train_rows, cal_rows
    train_unique = len(train_items)
    train_items, repeated = _repeat_items(args, train_items)
    _, _, model = load(args, amp, prepared=(cfg, tok))
    model.to(device)
    before = quality(cal_items, option_logits(model, cal_items, device, tok, cfg), [1.0, 1.0, 1.0])
    print(f"device {device} | train items {len(train_items)} | cal items {len(cal_items)}")
    print("cal before training:", json.dumps(before), flush=True)

    epochs, cal_logits, selection = fit(model, train_items, cal_items, args, device, dev_indices, tok, cfg)
    temperatures, fitted = calibrate(cal_items, cal_logits, temp_min=args.temp_min)
    calibrated = quality(cal_items, cal_logits, temperatures)
    official = official_calibration(cal_items, cal_logits)
    inputs = {
        "train_sha256": file_sha256(args.train),
        "cal_sha256": file_sha256(args.cal),
        "model_sha256": file_sha256(model_dir / "model.safetensors"),
        "config_sha256": file_sha256(model_dir / "rl_agent_config.json"),
    }
    settings = {name: getattr(args, name) for name in SETTINGS}
    device_name = torch.cuda.get_device_name(0) if amp else "cpu"
    items_summary = {
        "train": len(train_items),
        "train_unique": train_unique,
        "repeated": repeated,
        "cal": len(cal_items),
        "train_skipped": train_skipped,
        "cal_skipped": cal_skipped,
    }
    temp_map = {TYPE_NAMES[qtype]: round(value, 4) for qtype, value in enumerate(temperatures)}
    meta = _training_meta(inputs, settings, device_name, items_summary, epochs, temp_map)
    save(
        out,
        model,
        tok,
        cfg,
        temperatures,
        official=official if args.write_official_calibration else None,
        training_meta=meta,
    )
    receipt = {
        "schema": "laya-training-receipt/2",
        "trainer": {"loop": meta["loop"], "laya": meta["laya"]},
        "inputs": inputs,
        "settings": settings,
        "device": device_name,
        "items": items_summary,
        "cal_before_training": before,
        "epochs": epochs,
        "temperature": temp_map,
        "temperature_fitted": {TYPE_NAMES[qtype]: round(value, 4) for qtype, value in enumerate(fitted)},
        "official_calibration": official,
        "cal_calibrated": calibrated,
        "cal_by_family": grouped_quality(cal_items, cal_logits, temperatures, "family"),
        "cal_by_source": grouped_quality(cal_items, cal_logits, temperatures, "source"),
        "cal_by_question": _per_question(cal_items, cal_logits),
        "output": _output_hashes(out),
        "seconds": round(time.time() - started, 1),
    }
    _bind_training_result(receipt, selection, reference, out, model, tok, cfg, temperatures, device)
    (out / "training-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("temperatures", receipt["temperature"], "| cal calibrated", json.dumps(calibrated))
    return receipt


def train_multi_seed(args, seeds):
    return run_multi_seed(args, seeds, train)


def parser():
    parser = argparse.ArgumentParser(description=__doc__ and __doc__.splitlines()[0])
    parser.add_argument("--train", required=True, help="JSONL of cases: state, questions, gold")
    parser.add_argument("--cal", required=True, help="JSONL of cases the run never trains on")
    parser.add_argument("--model-dir", required=True, help="checkpoint directory to start from")
    parser.add_argument("--output-dir", required=True, help="a directory that does not exist yet")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=parse_seed_list, default=None, help="comma-separated seeds for multi-seed")
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8, help="micro-batches per optimizer update (official: 8)")
    parser.add_argument("--encoder-lr", type=float, default=2.5e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--temp-min", type=float, default=TEMP_MIN, help="lower clamp for per-type temperature fit")
    parser.add_argument(
        "--write-official-calibration",
        action="store_true",
        help="persist laya 0.6.0 temperature_by_options and abstention_thresholds into rl_agent_config.json",
    )
    parser.add_argument("--loss", default="rlcd", choices=sorted(LOSSES))
    parser.add_argument("--shuffle-options", type=_type_list, default=[], help="types whose options reorder per epoch")
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--head-max-len", type=int, default=256)
    parser.add_argument("--reference-set", help="frozen public cases for predictions from the saved checkpoint")
    parser.add_argument("--select-sources", type=_source_list, default=[], help="calibration sources to score")
    parser.add_argument("--repeat-sources", type=_source_list, default=[], help="training sources to repeat")
    parser.add_argument("--repeat", type=int, default=1, help="total copies per epoch of each selected training item")
    return parser


if __name__ == "__main__":
    parsed = parser().parse_args()
    if parsed.seeds:
        train_multi_seed(parsed, parsed.seeds)
    else:
        train(parsed)
