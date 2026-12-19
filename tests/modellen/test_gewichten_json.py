"""Ticket 13 fase 2b, stap 1: één JSON-formaat voor lineair, mlp en cnn, en het omzetten van de oude bestanden."""
import json
import sys
from pathlib import Path

import pytest

from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics import gewichten_json as gj

ROOT = Path(__file__).resolve().parents[2]
NAMES = list(cfg.MG_WEIGHTS) + ["tempo"]
CURRENT = {**cfg.MG_WEIGHTS, "tempo": cfg.MG_TEMPO}


def old_linear(path):
    path.write_text(json.dumps({"gewichten": CURRENT, "meta": {"datum": "x", "hyperparameters": {"lr": 1}, "resultaat": {"val": {}}}}))


def old_mlp(path):
    path.write_text(json.dumps({"kenmerken": NAMES, "scale": [2.0] * 23, "lineair_cp": CURRENT,
                                "hidden_gewicht": [[0.1] * 23, [-0.2] * 23], "hidden_bias": [0.0, 0.5],
                                "out_gewicht": [1.0, 2.0], "out_bias": 3.0, "meta": {"datum": "x"}}))


def test_write_model_numbers_versions_and_never_overwrites(tmp_path):
    body = {"kenmerken": NAMES, "gewichten": CURRENT}
    first = gj.write_model(tmp_path, "lineair", body, {"hyperparameters": {"lr": 1}})
    second = gj.write_model(tmp_path, "lineair", body, {}, vorige=first.name)
    assert (first.name, second.name) == ("mg_lineair_v1.json", "mg_lineair_v2.json")
    data = json.loads(second.read_text())
    assert data["versie"] == 2 and data["vorige"] == first.name and all(k in data for k in gj.SLEUTELS)
    assert json.loads(first.read_text())["hyperparameters"] == {"lr": 1}
    assert gj.latest(tmp_path, "lineair") == second and gj.latest(tmp_path, "mlp") is None


def test_old_files_are_read_in_the_new_shape(tmp_path):
    old_linear(tmp_path / "a.json")
    old_mlp(tmp_path / "b.json")
    lin, mlp = gj.read_model(tmp_path / "a.json"), gj.read_model(tmp_path / "b.json")
    assert lin["model"] == "lineair" and lin["gewichten"] == CURRENT and lin["hyperparameters"] == {"lr": 1}
    assert mlp["model"] == "mlp" and [l["naam"] for l in mlp["lagen"]] == ["layer1", "layer2"]
    assert mlp["lagen"][1]["gewicht"] == [[1.0, 2.0]] and mlp["gewichten"] == CURRENT


def test_invalid_file_is_refused(tmp_path):
    (tmp_path / "x.json").write_text('{"formaat": 2, "model": "lineair"}')
    with pytest.raises(ValueError, match="ontbrekend"):
        gj.read_model(tmp_path / "x.json")


def test_converter_keeps_old_files_and_moves_the_pointer(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts" / "training"))
    from zet_gewichten_om import main
    old_linear(tmp_path / "mg_weights_v1.json")
    old_mlp(tmp_path / "mg_correctie_2a_v1.json")
    (tmp_path / "actief.json").write_text(json.dumps({"mg": "mg_weights_v1.json", "correctie": "mg_correctie_2a_v1.json"}))
    assert [p.name for p in main(["--map", str(tmp_path)])] == ["mg_lineair_v1.json", "mg_mlp_v1.json"]
    assert (tmp_path / "mg_weights_v1.json").is_file()
    assert json.loads((tmp_path / "actief.json").read_text()) == {"lineair": "mg_lineair_v1.json", "mlp": "mg_mlp_v1.json"}
    assert main(["--map", str(tmp_path)]) == []  # tweede keer: niets nieuws, niets overschreven
    assert json.loads((tmp_path / "mg_mlp_v1.json").read_text())["meta"]["omgezet_uit"] == "mg_correctie_2a_v1.json"


def test_the_bot_loads_the_converted_files(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "MG_CORRECTION", None)
    monkeypatch.setattr(cfg, "MG_CORRECTION_FILE", None)
    old_mlp(tmp_path / "old.json")
    cfg.load_mg_correction(tmp_path / "old.json")
    old_rows = cfg.MG_CORRECTION
    gj.write_model(tmp_path, "mlp", {k: v for k, v in gj.read_model(tmp_path / "old.json").items()
                                   if k in ("kenmerken", "scale", "gewichten", "lagen")}, {})
    cfg.load_mg_correction(tmp_path / "mg_mlp_v1.json")
    assert cfg.MG_CORRECTION == old_rows


def test_a_mlp_file_is_not_accepted_as_linear_weights(tmp_path):
    old_mlp(tmp_path / "old.json")
    gj.write_model(tmp_path, "mlp", {k: v for k, v in gj.read_model(tmp_path / "old.json").items()
                                   if k in ("kenmerken", "scale", "gewichten", "lagen")}, {})
    with pytest.raises(ValueError, match="mg_lineair_v"):
        cfg.load_mg_weights(tmp_path / "mg_mlp_v1.json")
