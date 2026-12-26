#!/bin/bash
# Fetch the public GLiClass start, fine-tune it on a rented GPU for a fixed time, and mark the model ready to copy.
# Scoring happens after the copy, never here: a machine that is deleted on time must not still hold the only model.
#   ./rented_gliclass.sh ROUND TRAIN_SECONDS
set -euo pipefail
cd "$(dirname "$0")"
round=$1 allowed=$2
[[ $round =~ ^r6-[0-9]{8}$ && ! -e out/$round ]]
data=data/$round logs=logs/$round
mkdir -p "$logs" "out/$round" models/start
base=https://huggingface.co/knowledgator/gliclass-v4-edge/resolve/885af1af8a07edf4ed34df83ca0d995ed8201283
for file in config.json tokenizer.json tokenizer_config.json README.md model.safetensors; do
  [ -s "models/start/$file" ] || curl -sfL --retry 5 --max-time 900 -o "models/start/$file" "$base/$file"
done
sha256sum --check --strict --quiet push-sha256.txt
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.13.7/install.sh | sh
export PATH="$HOME/.local/bin:$PATH" HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python gliclass==0.1.22 torch==2.15.0 transformers==5.22.2 safetensors==0.8.0 \
  huggingface-hub==2.4.0 tokenizers==0.23.3 numpy==2.5.4
.venv/bin/python -c 'import torch; assert torch.cuda.is_available()'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$logs/gpu.txt"
sha256sum models/start/model.safetensors | tee "$logs/base-sha256.txt"
out=out/$round/typed-decisions-s0-ft
chars=60000 begun=$SECONDS  # a second try gets only the time that is left
until .venv/bin/python code/gliclass_trainer.py --model models/start --train "$data/train.jsonl" --dev "$data/dev.jsonl" \
  --out "$out" --passes 1 --seconds "$((allowed - SECONDS + begun))" --batch-chars "$chars" --accumulate $((60000 / chars)) >"$logs/train-$chars.log" 2>&1; do
  [ -s "$out/decision.json" ] && { echo "stopped early, keeping the last saved choice" | tee "$logs/partial.txt"; break; }
  ((allowed - SECONDS + begun > 1800)) || exit 1
  grep -q OutOfMemory "$logs/train-$chars.log" && ((chars > 20000)) || exit 1
  rm -rf "$out"
  chars=$((chars / 2))
done
python3 code/receipt.py "$out"
(cd "out/$round" && sha256sum ./*/model.safetensors ./*/rl_agent_config.json ./*/training-receipt.json) |
  tee "$logs/out-sha256.txt"
(cd "out/$round" && find . -type f -exec sha256sum {} +) >"$logs/all-sha256.txt"
echo finished >"$logs/done"
