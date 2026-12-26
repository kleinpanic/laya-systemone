"""The only way through a training round. Every step refuses to run when the one before it is missing or failed.

    gate.py seal ROUND --final FINAL.jsonl
    gate.py train ROUND --train TRAIN.jsonl --dev DEV.jsonl --checker CHECK_OVERLAP.py --tests OLD_TEST.jsonl ...
    gate.py permit ROUND --train TRAIN.jsonl --dev DEV.jsonl       before a machine is rented
    gate.py choose ROUND --model DIR
    gate.py open ROUND --model DIR --base DIR --previous DIR --cases OUT.jsonl
    gate.py verdict ROUND --scorer SCORE_FINAL.py --candidate P --base P --previous P --report OUT.json
    gate.py release --model DIR                                    before weights are published or served

Each step is written once to ledger/ROUND.json, carries the hash of the steps before it, and is committed to git. The final
test is opened for one chosen model. A second model needs a new round with a new final test.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "train"))
from choice import chosen

LEDGER = ROOT / "ledger"
STEPS = ("seal", "train", "choose", "open", "verdict")
MARKS = ("F1", "F2", "F3", "F4")


class Refused(SystemExit):
    def __init__(self, why):
        super().__init__(f"REFUSED: {why}")


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_id(folder):
    """The bytes that decide the answers: weights, fitted temperatures, config and tokenizer."""
    names = ("model.safetensors", "decision.json", "config.json", "tokenizer.json", "tokenizer_config.json")
    return {n: sha(Path(folder) / n) for n in names if (Path(folder) / n).exists()}


def link(entry):
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def load(name):
    """The steps of a round, after checking their order and that none was edited."""
    path = LEDGER / f"{name}.json"
    entries, before = json.loads(path.read_text()) if path.exists() else [], ""
    for entry, step in zip(entries, STEPS, strict=False):
        if entry["step"] != step or entry["before"] != before or entry["hash"] != link(entry):
            raise Refused(f"{path.name} was edited at step {step}")
        before = entry["hash"]
    return entries


def need(name, step):
    """The entries, when `step` is the next one to write."""
    entries = load(name)
    done = [e["step"] for e in entries]
    if step in done:
        raise Refused(f"{name}: step '{step}' is already recorded. It happens once; a new try is a new round")
    if len(done) >= len(STEPS) or STEPS[len(done)] != step:
        raise Refused(f"{name}: step '{step}' needs '{STEPS[STEPS.index(step) - 1]}' first")
    return entries


def add(name, entries, step, facts):
    now = datetime.now(UTC).isoformat(timespec="seconds")
    entry = {"step": step, "at": now, "before": entries[-1]["hash"] if entries else "", **facts}
    entry["hash"] = link(entry)
    LEDGER.mkdir(exist_ok=True)
    path = LEDGER / f"{name}.json"
    path.write_text(json.dumps([*entries, entry], indent=1) + "\n")
    subprocess.run(["git", "add", str(path)], cwd=LEDGER, check=True)
    message = f"chore({name}): gate step {step}"
    subprocess.run(["git", "commit", "-q", "-m", message, "--", str(path)], cwd=LEDGER, check=True)
    print(f"{name}: {step} recorded")


def step_of(entries, step):
    return next(e for e in entries if e["step"] == step)


def seal(args):
    entries = need(args.round, "seal")
    final = args.final.resolve()
    for other in LEDGER.glob("*.json"):
        if any(e.get("final_sha256") == sha(final) for e in load(other.stem)):
            raise Refused(f"this final test already belongs to round {other.stem}")
    add(args.round, entries, "seal", {"final": str(final), "final_sha256": sha(final), "marks": list(MARKS)})


def sealed(entries):
    first = step_of(entries, "seal")
    if sha(first["final"]) != first["final_sha256"]:
        raise Refused("the final test is not the one that was sealed")
    return Path(first["final"])


def train(args):
    entries = need(args.round, "train")
    no_overlap(args.checker, [args.train, args.dev], sealed(entries))
    with tempfile.TemporaryDirectory() as folder:
        for test in args.tests:  # older tests have no family, which the checker reads
            copy = Path(folder) / test.name
            with open(test, encoding="utf-8") as stream, open(copy, "w", encoding="utf-8") as out:
                out.writelines(json.dumps({"family": "test"} | json.loads(line)) + "\n" for line in stream)
            no_overlap(args.checker, [args.train], copy)
    shared = families(args.train) & families(args.dev)
    if shared:
        raise Refused(f"{len(shared)} families are in both training and development rows")
    facts = {
        "train_sha256": sha(args.train),
        "dev_sha256": sha(args.dev),
        "tests": {t.name: sha(t) for t in args.tests},
    }
    add(args.round, entries, "train", facts)


def no_overlap(checker, files, test):
    """The checker ends with 0 only when no whole text, long run of words or tool description is shared."""
    command = [str(x) for x in (sys.executable, "-I", checker, *files, "--final", test)]
    done = subprocess.run(command, check=False, capture_output=True, text=True)
    if done.returncode != 0 and done.stderr:
        raise Refused(f"the overlap check with {test.name} could not run: {done.stderr.strip().splitlines()[-1]}")
    if done.returncode != 0:
        raise Refused(f"rows overlap {test.name}")


def families(path):
    with open(path, encoding="utf-8") as stream:
        return {json.loads(line)["family"] for line in stream}


def permit(args):
    entries = load(args.round)
    if [e["step"] for e in entries] != ["seal", "train"]:
        raise Refused(f"{args.round}: training needs exactly the steps seal and train")
    checked = step_of(entries, "train")
    if (sha(args.train), sha(args.dev)) != (checked["train_sha256"], checked["dev_sha256"]):
        raise Refused("these rows are not the ones that were checked")
    print("PERMIT_OK")


def choose(args):
    entries = need(args.round, "choose")
    decision = json.loads((args.model / "decision.json").read_text())
    kept = chosen(decision["dev"])
    if any(decision["kept"][k] != kept[k] for k in ("done", "share", "score")):
        raise Refused("this is not the model that the development rule picks")
    if kept["share"] == 0:
        raise Refused("the rule picks the untrained model: training did not help, so there is nothing to test")
    add(args.round, entries, "choose", {"model": model_id(args.model), "kept": decision["kept"]})


def open_final(args):
    entries, final = load(args.round), None
    models = {"candidate": model_id(args.model), "base": model_id(args.base), "previous": model_id(args.previous)}
    if [e["step"] for e in entries] == list(STEPS[:4]):  # a crashed scoring run may be repeated with the same models
        if step_of(entries, "open")["models"] != models:
            raise Refused("the final test was opened for other models")
        final = sealed(entries)
    else:
        entries = need(args.round, "open")
        if step_of(entries, "choose")["model"] != models["candidate"]:
            raise Refused("this is not the chosen model")
        final = sealed(entries)
        add(args.round, entries, "open", {"models": models})
    with open(final, encoding="utf-8") as stream, open(args.cases, "w", encoding="utf-8") as out:
        for line in stream:  # without the answers
            row = json.loads(line)
            out.write(json.dumps({k: row[k] for k in ("id", "state", "questions")}) + "\n")


def verdict(args):
    entries = need(args.round, "verdict")
    final = sealed(entries)
    answers = {"candidate": args.candidate, "base": args.base, "r16": args.previous}
    command = [sys.executable, "-I", args.scorer, final, "--json", args.report]
    for name, path in answers.items():
        command += [f"--{name}", path]
    args.report.unlink(missing_ok=True)
    subprocess.run([str(x) for x in command], check=False)  # it ends with 1 when a mark is missed
    if not args.report.exists():
        raise Refused("the scorer wrote no report")
    report = json.loads(args.report.read_text())
    if report["sha256"] != step_of(entries, "seal")["final_sha256"] or set(report["marks"]) != set(MARKS):
        raise Refused("the report is about another test or other marks")
    facts = {
        "pass": all(report["marks"][m] is True for m in MARKS),
        "marks": report["marks"],
        "compare": report["compare"],
        "scorer_sha256": sha(args.scorer),
        "answers_sha256": {k: sha(p) for k, p in answers.items()},
    }
    add(args.round, entries, "verdict", facts)
    print("PASS" if facts["pass"] else "FAIL")


def receipt(folder):
    """The proof that this exact model passed its final test. Raises when there is none."""
    model = model_id(folder)
    for path in sorted(LEDGER.glob("*.json")):
        entries = load(path.stem)
        if len(entries) == len(STEPS) and step_of(entries, "choose")["model"] == model:
            last = entries[-1]
            if last["pass"] is not True or not all(last["marks"][m] is True for m in MARKS):
                raise Refused(f"this model failed its final test in round {path.stem}")
            return {
                "round": path.stem,
                "final_sha256": step_of(entries, "seal")["final_sha256"],
                "model_sha256": model["model.safetensors"],
                "marks": last["marks"],
                "ledger": last["hash"],
            }
    raise Refused("no round has a passing final test for this exact model")


def release(args):
    print(json.dumps(receipt(args.model)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    needs = {
        "seal": (seal, "final"),
        "train": (train, "train", "dev", "checker"),
        "permit": (permit, "train", "dev"),
        "choose": (choose, "model"),
        "open": (open_final, "model", "base", "previous", "cases"),
        "verdict": (verdict, "scorer", "candidate", "base", "previous", "report"),
        "release": (release, "model"),
    }
    for name, (run, *paths) in needs.items():
        command = commands.add_parser(name)
        command.set_defaults(run=run)
        if name != "release":
            command.add_argument("round")
        for path in paths:
            command.add_argument(f"--{path}", type=Path, required=True)
        if name == "train":
            command.add_argument("--tests", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
