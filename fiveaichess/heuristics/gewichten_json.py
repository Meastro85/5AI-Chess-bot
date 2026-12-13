"""Het JSON-formaat van de netwerkgewichten (ticket 13, fase 2b): één schema voor lineair, mlp en cnn.

Geen torch: de bot, de omzetter en de tests lezen dit ook zonder PyTorch. Schema: docs/Documentatie.md.
"""
import json
from datetime import datetime
from pathlib import Path

FORMAT = 2
MODELLEN = ("lineair", "mlp", "cnn", "nnue")
SLEUTELS = ("formaat", "model", "versie", "vorige", "kenmerken", "scale", "gewichten", "lagen", "uitvoer",
            "hyperparameters", "resultaat", "meta")
SLEUTELS_NNUE = ("formaat", "model", "versie", "vorige", "invoer", "kenmerken_mg", "gewichten_mg", "kenmerken_eg",
                 "gewichten_eg", "lagen", "uitvoer", "hyperparameters", "resultaat", "meta")


def _stem(model: str) -> str:
    return "nnue" if model == "nnue" else f"mg_{model}"  # spec 10: nnue_v<n>.json


def next_path(folder, model: str) -> tuple[Path, int]:
    """Het eerstvolgende vrije mg_<model>_v<n>.json (nnue_v<n>.json) in de map."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while (folder / f"{_stem(model)}_v{n}.json").exists():
        n += 1
    return folder / f"{_stem(model)}_v{n}.json", n


def latest(folder, model: str) -> Path | None:
    """De hoogste bestaande versie van dit model, of None (= eerste run: start vanaf de config)."""
    path, n = next_path(folder, model)
    return None if n == 1 else path.with_name(f"{_stem(model)}_v{n - 1}.json")


def write_model(folder, model: str, body: dict, meta: dict, vorige: str | None = None) -> Path:
    """Schrijf een nieuw versiebestand; een bestaand bestand wordt nooit overschreven."""
    assert model in MODELLEN, model
    meta = dict(meta)
    path, n = next_path(folder, model)
    base = {} if model == "nnue" else {"scale": None, "lagen": [], "uitvoer": ["cp"]}
    data = {"formaat": FORMAT, "model": model, "versie": n, "vorige": vorige, **base, **body,
            "hyperparameters": meta.pop("hyperparameters", {}), "resultaat": meta.pop("resultaat", {}),
            "meta": {"datum": datetime.now().isoformat(timespec="seconds"), **meta}}
    check(data)
    with open(path, "x", encoding="utf-8") as f:  # "x": faalt als het bestand toch al bestaat
        json.dump(data, f, indent=2)
    return path


def check(data: dict) -> None:
    missing = [k for k in (SLEUTELS_NNUE if data.get("model") == "nnue" else SLEUTELS) if k not in data]
    if missing or data["model"] not in MODELLEN or data["formaat"] != FORMAT:
        raise ValueError(f"geen geldig netwerkbestand (formaat {FORMAT}): ontbrekend {missing}, model {data.get('model')}")


def read_model(path) -> dict:
    """Lees een netwerkbestand; de oude bestanden (ticket 13 fase 1 en 2a, ticket 14) worden onderweg omgezet."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "formaat" in data:
        check(data)
        return data
    if "hidden_gewicht" in data:
        return convert_mlp(data)
    if "gewichten" in data:
        return convert_linear(data)
    raise ValueError(f"{path}: geen gewichten ('gewichten' of 'hidden_gewicht' ontbreekt)")


def _upgrade(model: str, body: dict, old_meta: dict) -> dict:
    meta = dict(old_meta)
    return {"formaat": FORMAT, "model": model, "versie": None, "vorige": None, "scale": None, "lagen": [],
            "uitvoer": ["cp"], **body, "hyperparameters": meta.pop("hyperparameters", {}),
            "resultaat": meta.pop("resultaat", {}), "meta": meta}


def convert_linear(old: dict) -> dict:
    return _upgrade("lineair", {"kenmerken": list(old["gewichten"]), "gewichten": old["gewichten"]}, old.get("meta", {}))


def convert_mlp(old: dict) -> dict:
    hidden = len(old["hidden_bias"])
    lagen = [{"naam": "layer1", "soort": "linear", "in": len(old["kenmerken"]), "uit": hidden, "activatie": "relu",
              "gewicht": old["hidden_gewicht"], "bias": old["hidden_bias"]},
             {"naam": "layer2", "soort": "linear", "in": hidden, "uit": 1, "activatie": None,
              "gewicht": [old["out_gewicht"]], "bias": [old["out_bias"]]}]
    return _upgrade("mlp", {"kenmerken": old["kenmerken"], "scale": old["scale"], "gewichten": old["lineair_cp"],
                            "lagen": lagen}, old.get("meta", {}))
