"""Write the training receipt the copy-back check reads. That check knows Laya's folder layout, so the config and the
tokenizer are also stored under the names it expects.

    python receipt.py MODEL_DIR
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

folder = Path(sys.argv[1])
receipt = json.loads((folder / "decision.json").read_text())
assets = {}
for name in ("encoder/config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"):
    target = folder / name
    target.parent.mkdir(exist_ok=True)
    shutil.copyfile(folder / target.name, target)
    assets[name] = hashlib.sha256(target.read_bytes()).hexdigest()
receipt["output"] = {"assets_sha256": assets}
shutil.copyfile(folder / "config.json", folder / "rl_agent_config.json")
(folder / "training-receipt.json").write_text(json.dumps(receipt, indent=1))
