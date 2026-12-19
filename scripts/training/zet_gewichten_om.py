"""Zet de oude gewichtenbestanden om naar het nieuwe formaat (ticket 13, fase 2b).

    python scripts\\training\\zet_gewichten_om.py            # mg_weights_v<n> -> mg_lineair_v<n>, mg_correctie_2a_v<n> -> mg_mlp_v<n>

De oude bestanden blijven staan; een bestaand nieuw bestand wordt nooit overschreven. actief.json wordt
bijgewerkt naar de nieuwe sleutels (`lineair`, `mlp`) als het naar een omgezet bestand wees.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fiveaichess.heuristics.gewichten_json import read_model  # noqa: E402

OUD = (("mg_weights_v", "lineair", ("mg", "lineair")), ("mg_correctie_2a_v", "mlp", ("correctie", "mlp")))


def main(argv=None) -> list[Path]:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--map", default="fiveaichess/gewichten")
    folder = Path(p.parse_args(argv).map)
    pointer_path = folder / "actief.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8")) if pointer_path.is_file() else {}
    new_pointer, written = {}, []
    for prefix, model, (old_key, new_key) in OUD:
        for old in sorted(folder.glob(f"{prefix}*.json")):
            n = int(re.fullmatch(rf"{prefix}(\d+)\.json", old.name).group(1))
            data = read_model(old)
            data["versie"] = n
            data["vorige"] = f"mg_{model}_v{n - 1}.json" if (folder / f"{prefix}{n - 1}.json").exists() else None
            data["meta"]["omgezet_uit"] = old.name
            target = folder / f"mg_{model}_v{n}.json"
            if not target.exists():
                with open(target, "x", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                written.append(target)
            if pointer.get(old_key) == old.name:
                new_pointer[new_key] = target.name
    for k, v in pointer.items():  # onbekende sleutels blijven staan
        if k not in ("mg", "correctie", "lineair", "mlp") or (k in ("lineair", "mlp") and k not in new_pointer):
            new_pointer.setdefault(k, v)
    if pointer and new_pointer != pointer:
        pointer_path.write_text(json.dumps(new_pointer), encoding="utf-8")
    print("omgezet:", ", ".join(p.name for p in written) or "niets nieuws", "| actief.json:", new_pointer or pointer)
    return written


if __name__ == "__main__":
    main()
