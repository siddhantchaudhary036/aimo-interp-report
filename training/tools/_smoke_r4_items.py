"""Temporary CPU smoke for modal_r4.load_items (deleted after use). **Agent: Siddhant's agent**."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modal_r4 as m  # noqa: E402

root = m.WORK / "features"
tx = m.texts()
print("dev texts", len(tx["dev"]), "train texts", len(tx["train"]))
for model in m.MODELS:
    it = m.load_items(root, "train", model, tx)
    lens = [len(g) for _, _, gs in it for g in gs]
    print(model, "train cases", len(it), "gens", len(lens), "K", sorted({len(gs) for _, _, gs in it}),
          "len min/max", min(lens), max(lens), "keys", [k for k, _, _ in it][:5])
for model in m.DEV_MODELS:
    d = root / "cc_v1" / "dev" / m.sid(model)
    if d.exists():
        it = m.load_items(root, "dev", model, tx)
        lens = [len(g) for _, _, gs in it for g in gs]
        print(model, "dev cases", len(it), "gens", len(lens), "K", sorted({len(gs) for _, _, gs in it}),
              "len min/max", min(lens), max(lens))
print(m.plan_for(m.MODELS))
