#!/bin/bash
# The general round on a rented GPU: measure the speed, train as many passes as fit, then answer the test files.
#   ./rented.sh ROUND TRAIN_SECONDS
# Expects code/, data/ROUND/{train,cal}.jsonl, data/ROUND/tests/*.jsonl, data/ROUND/trainer.args and models/start.
set -euo pipefail
cd "$(dirname "$0")"
round=$1 allowed=$2
[[ $round =~ ^r6-[0-9]{8}$ && ! -e out/$round ]]
sha256sum --check --strict --quiet push-sha256.txt
data=data/$round logs=logs/$round
mkdir -p "$logs" "out/$round"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.13.7/install.sh | sh
export PATH="$HOME/.local/bin:$PATH" HF_HUB_DISABLE_TELEMETRY=1
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python laya==0.6.0 torch==2.15.0 transformers==5.22.2 safetensors==0.8.0 \
  huggingface-hub==2.4.0 tokenizers==0.23.3 numpy==2.5.4
.venv/bin/python -c 'import torch; assert torch.cuda.is_available()'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$logs/gpu.txt"
sha256sum models/start/model.safetensors | tee "$logs/base-sha256.txt"
mapfile -t args <"$data/trainer.args"
train() { .venv/bin/python code/trainer.py --model-dir models/start --device cuda "${args[@]}" "$@"; }

# One pass over 4,000 random rows. Its time includes start-up, so the estimate errs on the slow side.
shuf -n 4000 --random-source=<(yes) "$data/train.jsonl" >probe-train.jsonl
head -n 200 "$data/cal.jsonl" >probe-cal.jsonl
train --train probe-train.jsonl --cal probe-cal.jsonl --output-dir probe --epochs 1 >"$logs/probe.log" 2>&1
took=$(.venv/bin/python -c 'import json; print(int(json.load(open("probe/training-receipt.json"))["seconds"]))')
pass=$((took * $(wc -l <"$data/train.jsonl") / 4000))
epochs=1
((2 * pass < allowed)) && epochs=2
((3 * pass < allowed)) && epochs=3
echo "probe $took s, one pass about $pass s, allowed $allowed s: $epochs passes" | tee "$logs/start.txt"
if ((pass > allowed)); then  # the rows are shuffled, so the first ones are a fair part
  keep=$(($(wc -l <"$data/train.jsonl") * allowed / pass))
  head -n "$keep" "$data/train.jsonl" >train-part.jsonl
  echo "one pass does not fit: training on the first $keep rows" | tee -a "$logs/start.txt"
fi
rm -rf probe

rows=$data/train.jsonl
[ -e train-part.jsonl ] && rows=train-part.jsonl
train --train "$rows" --cal "$data/cal.jsonl" --output-dir "out/$round/typed-decisions-s0-ft" \
  --epochs "$epochs" 2>&1 | tee "$logs/typed-decisions-s0.log"
# Laya rewrites tokenizer_config.json when it loads a model, which breaks the copy-back check. Score a copy.
cp -r "out/$round/typed-decisions-s0-ft" models/new
for cases in "$data"/tests/*.jsonl; do
  timeout 1200 .venv/bin/python code/predict.py --model models/new --cases "$cases" \
    --out "$logs/preds_$(basename "$cases")" 2>&1 | tail -3 || echo "$cases" >>"$logs/scoring-failed"
done
(cd "out/$round" && sha256sum ./*/model.safetensors ./*/rl_agent_config.json ./*/training-receipt.json) |
  tee "$logs/out-sha256.txt"
echo finished >"$logs/done"
