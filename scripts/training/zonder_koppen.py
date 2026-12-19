"""Diagnose (spec 10): een kopie van een nnue-bestand met de koppen op nul, dus alleen de bevroren lineaire lijnen.

    python scripts\training\zonder_koppen.py fiveaichess\gewichten\nnue_v3.json

Schrijft fiveaichess\gewichten\nnue_v3_zonder_koppen.json; speel daarmee om het effect van de NNUE-koppen te isoleren.
"""
import json
import sys
from pathlib import Path

src = Path(sys.argv[1])
data = json.loads(src.read_text(encoding="utf-8"))
for layer in data["lagen"]:
    if layer["naam"] in ("layer_mg", "layer_eg"):
        layer["gewicht"] = [[0.0] * layer["in"]]
        layer["bias"] = [0.0]
out = src.with_name(src.stem + "_zonder_koppen.json")
out.write_text(json.dumps(data), encoding="utf-8")
print(f"Geschreven: {out}")
