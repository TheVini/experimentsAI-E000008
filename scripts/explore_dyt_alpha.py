"""Exploratory (NOT pre-registered): does DyT's poor result come from its fixed alpha init (0.5)?
Runs DyT with the best tuned `dyt` configuration and alpha init in {2, 8, 32}, seeds 0-4, final protocol (test loss)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from src import data, main as M, model

cfg = {k: v for k, v in yaml.safe_load(open(ROOT / "configs" / "best_dyt.yaml", encoding="utf-8")).items() if k in ("lr", "wd", "beta2")}
d = data.load(M.DEV)
out = {}
for a0 in (2.0, 8.0, 32.0):
    model.DyT.__init__.__defaults__ = (a0,)
    losses = []
    for seed in range(5):
        r = M.run_logged(f"explore-dyt-alpha{a0:g}-s{seed}", lambda: M.train_one("dyt", cfg, seed, M.SPACE["steps_final"], d, "test"))
        losses.append(r["loss"]); print(a0, seed, r["loss"], flush=True)
    out[str(a0)] = losses
(ROOT / "results" / "exploratory_dyt_alpha.json").write_text(json.dumps({"cfg": cfg, "test_loss_by_alpha_init": out}, indent=1), encoding="utf-8")
