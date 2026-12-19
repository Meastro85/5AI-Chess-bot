"""Ticket 13, fase 1: grid search voor de middenspelgewichten, zoals Optimize_hyperparameters_linear_regression.py.

Kiest op het validatieverlies; de testset wordt pas daarna één keer gebruikt (met train_middenspel.py --finale-test).
    python scripts\\training\\optimaliseer_middenspel.py
"""
import contextlib
import csv
import io
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_middenspel import main as train  # noqa: E402

## GRID
learning_rates = [1e-3, 1e-2, 1e-1]
batch_sizes = [64, 256, 1024]
anchors = [0, 1e-7, 1e-6, 1e-5]

results = []
combos = list(itertools.product(learning_rates, batch_sizes, anchors))
for i, (lr, bs, anchor) in enumerate(combos, start=1):
    with contextlib.redirect_stdout(io.StringIO()):  # de uitvoer per run is hier niet nodig
        r = train(["--lr", str(lr), "--batch-size", str(bs), "--anker", str(anchor), "--stil"])
    val = r["resultaat"]["val"]
    results.append({"lr": lr, "batch_size": bs, "anker": anchor, "epochs": r["epochs"],
                    "train_verlies": r["resultaat"]["train"]["verlies"], "val_verlies": val["verlies"],
                    "val_rmse_cp": val["rmse_cp"], "val_correlatie": val["correlatie"],
                    **{f"w_{k}": round(w, 2) for k, w in r["gewichten"].items()}})
    print(f"[{i}/{len(combos)}] lr={lr:<6g} bs={bs:<5d} anker={anchor:<6g} val verlies={val['verlies']:.5f} "
          f"correlatie={val['correlatie']:.3f} ({r['epochs']} epochs)", flush=True)

results.sort(key=lambda r: r["val_verlies"])
out = Path("reports/middenspel_hyperparameters_fase1.csv")
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

a0 = r["a0"]["val"]["verlies"]
best = results[0]
print(f"\nA0 (huidige gewichten) val verlies: {a0:.5f}")
print(f"Beste: lr={best['lr']}, batch_size={best['batch_size']}, anker={best['anker']}, "
      f"val verlies {best['val_verlies']:.5f}")
print(f"Alle resultaten: {out}")
print(f"Finale run: python scripts\\training\\train_middenspel.py --lr {best['lr']} --batch-size {best['batch_size']} "
      f"--anker {best['anker']} --finale-test --export")
