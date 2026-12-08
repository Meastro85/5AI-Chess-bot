import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fiveaichess.heuristics import config as cfg

ROOT = Path(__file__).resolve().parents[1]


def weights_file(path, tempo):
    path.write_text(json.dumps({"gewichten": {**cfg.MG_WEIGHTS, "tempo": tempo}}), encoding="utf-8")
    return path


def test_no_env_and_no_pointer_gives_the_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("FIVEAICHESS_MG_WEIGHTS")
    assert cfg.weights_file_to_load(tmp_path / "actief.json") is None


def test_pointer_names_the_file_next_to_it(tmp_path, monkeypatch):
    monkeypatch.delenv("FIVEAICHESS_MG_WEIGHTS")
    cfg.set_active_mg_weights(tmp_path / "mg_weights_v2.json")
    assert cfg.weights_file_to_load(tmp_path / "actief.json") == str(tmp_path / "mg_weights_v2.json")


def test_env_wins_over_pointer_and_geen_means_defaults(tmp_path, monkeypatch):
    cfg.set_active_mg_weights(tmp_path / "mg_weights_v2.json")
    pointer = tmp_path / "actief.json"
    assert cfg.weights_file_to_load(pointer) is None  # conftest: "geen"
    monkeypatch.setenv("FIVEAICHESS_MG_WEIGHTS", "x.json")
    assert cfg.weights_file_to_load(pointer) == "x.json"


def test_broken_pointer_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.delenv("FIVEAICHESS_MG_WEIGHTS")
    pointer = tmp_path / "actief.json"
    for text in ("{}", "geen json", '["mg"]'):
        pointer.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="actief.json"):
            cfg.weights_file_to_load(pointer)
    pointer.write_text('{"mg": "bestaat_niet.json"}', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="bestaat_niet"):  # geen stille terugval op v0
        cfg.load_mg_weights(cfg.weights_file_to_load(pointer))


def test_geen_restores_the_defaults(tmp_path, monkeypatch):
    for name in ("MG_WEIGHTS", "MG_TEMPO", "MG_WEIGHTS_FILE"):
        monkeypatch.setattr(cfg, name, getattr(cfg, name))
    cfg.load_mg_weights(weights_file(tmp_path / "w.json", 25))
    assert cfg.MG_TEMPO == 25
    cfg.load_mg_weights("geen")
    assert cfg.MG_TEMPO == cfg.MG_DEFAULT[1] == 10 and cfg.MG_WEIGHTS_FILE is None


def test_engine_names_the_active_weights(tmp_path):
    path = weights_file(tmp_path / "mijn_gewichten.json", 25)
    run = lambda env: subprocess.run([sys.executable, "-m", "fiveaichess.engines.example_engine"], input="uci\nquit\n",
                                     capture_output=True, text=True, cwd=ROOT, env={**os.environ, **env}, timeout=60).stdout
    assert "id name ChessAgent (mijn_gewichten)" in run({"FIVEAICHESS_MG_WEIGHTS": str(path)})
    assert "id name ChessAgent\n" in run({"FIVEAICHESS_MG_WEIGHTS": "geen"}).replace("\r", "")


def test_a_correction_file_is_refused_with_a_clear_message(tmp_path):
    (tmp_path / "mg_correctie_2a_v1.json").write_text(json.dumps({"lineair_cp": {}, "meta": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="mg_lineair_v"):
        cfg.load_mg_weights(tmp_path / "mg_correctie_2a_v1.json")
