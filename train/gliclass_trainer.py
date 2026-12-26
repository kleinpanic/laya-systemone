"""Fine-tune a GLiClass checkpoint on typed decision rows (state, questions, gold). One GPU.

    python gliclass_trainer.py --model START --train train.jsonl --dev dev.jsonl --out OUT --seconds 6000

The loss is cross-entropy against the gold probabilities over the options of each question. Option order is shuffled,
except for scores. It trains until the time is used up or the passes are done. The learning rate follows the time used, so
a run always ends at the low rate.

The development rows come from source datasets that are not in the training rows, so they measure skill on unseen tasks.
At several points of the run the weights, and mixes of them with the starting weights, answer the development rows. The
mix with the best mean over families is kept, or one within TIE of it that has more of the starting weights.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from choice import chosen
from gliclass import GLiClassModel, ZeroShotClassificationPipeline
from gliclass_rows import options, plain, state_text


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line]


def items(rows, max_chars):
    for row in rows:
        text = state_text(row["state"])
        for name, gold in row["gold"].items():
            question = row["questions"][name]
            keys, labels = options(question)
            asked = plain(question.get("instructions") or "")
            room = max(500, max_chars - len(asked) - sum(map(len, labels)))
            share = [float(gold["probabilities"].get(k, 0)) for k in keys]
            yield {
                "text": text[:room],
                "asked": asked,
                "labels": labels,
                "share": share,
                "label": keys.index(str(gold["label"])),
                "type": question["type"],
                "family": row.get("family", "all"),
                "size": len(text[:room]) + len(asked) + sum(map(len, labels)) + 8 * len(labels),
            }


def batches(data, chars, rng):
    """Groups of similar length, at most `chars` characters after padding, in random order."""
    order = sorted(range(len(data)), key=lambda i: data[i]["size"] * rng.uniform(0.85, 1.15))
    groups, group, widest = [], [], 0
    for i in order:
        widest = max(widest, data[i]["size"])
        if group and (widest * (len(group) + 1) > chars or len(group) == 32):
            groups.append(group)
            group, widest = [], data[i]["size"]
        group.append(data[i])
    groups.append(group)
    rng.shuffle(groups)
    return groups


def logits_of(model, pipe, group):
    inputs = pipe.prepare_inputs(
        [x["text"] for x in group], [x["labels"] for x in group], prompt=[x["asked"] or " " for x in group]
    )
    count = max(len(x["labels"]) for x in group)
    with torch.autocast(model.device.type, dtype=torch.bfloat16):
        logits = model(**inputs, max_num_classes=count).logits
    logits = logits[:, :count].float()
    real = torch.tensor([[j < len(x["labels"]) for j in range(count)] for x in group], device=logits.device)
    return logits.masked_fill(~real, -1e4)


def shuffled(item, rng):
    if item["type"] == "score":
        return item
    order = rng.sample(range(len(item["labels"])), len(item["labels"]))
    return item | {"labels": [item["labels"][i] for i in order], "share": [item["share"][i] for i in order]}


@torch.no_grad()
def answers(model, pipe, data, chars):
    model.eval()
    found = {}
    for n, item in enumerate(data):
        item["n"] = n
    for group in batches(data, 2 * chars, random.Random(0)):
        for item, row in zip(group, logits_of(model, pipe, group).cpu(), strict=True):
            found[item["n"]] = row[: len(item["labels"])]
    model.train()
    return [found[n] for n in range(len(data))]


def temperatures(data, found):
    grid = [0.4 * 1.03**i for i in range(80)]
    out = {}
    for kind in ("choice", "noul", "score"):
        pairs = [(row, x["label"]) for x, row in zip(data, found, strict=True) if x["type"] == kind]
        if pairs:
            out[kind] = min(grid, key=lambda t: sum(-torch.log_softmax(r / t, -1)[y].item() for r, y in pairs))
    return out


class Choice:
    """Answers the development rows with mixes of trained and starting weights, and says which mix to keep."""

    def __init__(self, model, pipe, data, chars, shares, folder):
        self.model, self.pipe, self.data, self.chars, self.shares = model, pipe, data, chars, shares
        self.start, self.table, self.trained, self.folder = self.weights(), [], {}, folder
        self.look(0.0, [0.0])

    def weights(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    @torch.no_grad()
    def load(self, weights):
        own = self.model.state_dict()
        for k, v in weights.items():
            own[k].copy_(v)

    def mix(self, done, share):
        new = self.trained[done]
        return {k: self.start[k].lerp(v, share) if v.is_floating_point() else v for k, v in new.items()}

    def look(self, done, shares=None):
        done, begin = round(done, 2), time.time()
        now = self.trained[done] = self.weights()
        for share in shares or self.shares:
            self.load(self.mix(done, share))
            found = answers(self.model, self.pipe, self.data, self.chars)
            fitted, families = temperatures(self.data, found), {}
            for x, r in zip(self.data, found, strict=True):
                loss = -torch.log_softmax(r / fitted[x["type"]], -1)[x["label"]].item()
                families.setdefault(x["family"], []).append((int(r.argmax()) == x["label"], loss))
            mean = {f: [sum(c) / len(v) for c in zip(*v, strict=True)] for f, v in families.items()}
            tools = [m[0] for f, m in mean.items() if f.startswith("tool_")]
            general = [m[0] for f, m in mean.items() if not f.startswith("tool_")]
            entry = {"done": done, "share": share, "general": sum(general) / len(general)}
            entry["tools"] = sum(tools) / len(tools) if tools else entry["general"]
            entry["score"] = 0.75 * entry["general"] + 0.25 * entry["tools"]
            entry["log_loss"] = sum(m[1] for m in mean.values()) / len(mean)
            entry |= {"temperatures": fitted, "families": {f: round(m[0], 4) for f, m in mean.items()}}
            self.table.append(entry)
            print(
                "dev",
                done,
                share,
                *(f"{k} {entry[k]:.4f}" for k in ("general", "tools", "score", "log_loss")),
                flush=True,
            )
        self.load(now)
        print(f"dev look took {time.time() - begin:.0f} s", flush=True)

    def save(self):
        """Store the mix to keep so far."""
        kept = chosen(self.table)
        now = self.weights()
        self.load(self.mix(kept["done"], kept["share"]))
        kind = next(self.model.parameters()).dtype
        self.model.to(torch.bfloat16).save_pretrained(str(self.folder))
        self.model.to(kind)
        self.pipe.tokenizer.save_pretrained(str(self.folder))
        self.load(now)
        return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("model", "train", "dev", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True, help="training time, without the final scoring")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--head-lr", type=float, default=5e-5)
    parser.add_argument("--batch-chars", type=int, default=60000, help="characters per micro-batch after padding")
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--max-chars", type=int, default=9000)
    parser.add_argument("--looks", type=int, default=4, help="times the development rows are answered")
    parser.add_argument(
        "--shares", type=float, nargs="+", default=[0.2, 0.4, 0.7, 1.0], help="trained share of each mix"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.manual_seed(0)
    rng = random.Random(0)
    model = GLiClassModel.from_pretrained(str(args.model), dtype=torch.float32).to(args.device).train()
    model.model.encoder_model.gradient_checkpointing_enable()
    pipe = ZeroShotClassificationPipeline(
        model,
        str(args.model),
        max_length=4096,
        classification_type="single-label",
        device=args.device,
        progress_bar=False,
    ).pipe
    model.train()
    data, dev = list(items(read(args.train), args.max_chars)), list(items(read(args.dev), args.max_chars))
    shared = {x["family"] for x in data} & {x["family"] for x in dev}
    assert not shared, f"families in both files: {sorted(shared)[:5]}"
    choice = Choice(model, pipe, dev, args.batch_chars, args.shares, args.out)
    encoder = {id(p) for p in model.model.encoder_model.parameters()}
    groups = [
        {"params": [p for p in model.parameters() if p.requires_grad and id(p) in encoder], "lr": args.lr},
        {"params": [p for p in model.parameters() if p.requires_grad and id(p) not in encoder], "lr": args.head_lr},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01, fused=True)
    start, step, seen, losses, looks = time.time(), 0, 0, [], 0
    plan = [g for _ in range(args.passes) for g in batches(data, args.batch_chars, rng)]
    heaviest = max(
        plan, key=lambda g: len(g) * max(x["size"] for x in g)
    )  # first, so that too little memory shows at once
    plan.insert(0, heaviest)

    def record(finished, seconds):
        """Save the mix to keep so far with its receipt, so that a later failure cannot lose the run."""
        kept = choice.save()
        receipt = {
            "finished": finished,
            "seconds": round(seconds),
            "steps": step,
            "questions_seen": seen,
            "questions": len(data),
            "temperatures": kept["temperatures"],
            "kept": {k: kept[k] for k in ("done", "share", "general", "tools", "score", "log_loss")},
            "dev": choice.table,
            "settings": {k: str(v) for k, v in vars(args).items()},
            "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
        }
        (args.out / "decision.json").write_text(json.dumps(receipt, indent=1))
        return kept

    for n, group in enumerate(plan):
        done = max((time.time() - start) / args.seconds, n / len(plan))
        if done >= 1:
            break
        group = [shuffled(x, rng) for x in group]
        logits = logits_of(model, pipe, group)
        share = torch.zeros_like(logits)
        for i, x in enumerate(group):
            share[i, : len(x["share"])] = torch.tensor(x["share"])
        loss = -(share * torch.log_softmax(logits, -1)).sum(-1).mean()
        (loss / args.accumulate).backward()
        losses.append(loss.item())
        seen += len(group)
        if (n + 1) % args.accumulate == 0:
            rate = min(1.0, (done + 0.002) / 0.05) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * done)))
            for g, base in zip(optimizer.param_groups, (args.lr, args.head_lr), strict=True):
                g["lr"] = base * rate
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if done * args.looks >= looks + 1:
                looks, paused = looks + 1, time.time()
                choice.look(done)
                record(False, paused - start)
                start += time.time() - paused  # answering the development rows is not training time
            if step % 100 == 0:
                mean = sum(losses[-300:]) / len(losses[-300:])
                print(
                    f"step {step} seen {seen}/{len(data)} loss {mean:.4f} done {done:.2f} {time.time() - start:.0f} s",
                    flush=True,
                )
    seconds = time.time() - start
    if looks < args.looks:
        choice.look(1.0)
    kept = record(True, seconds)
    print("kept", kept["done"], kept["share"], round(kept["score"], 4), flush=True)


if __name__ == "__main__":
    main()
