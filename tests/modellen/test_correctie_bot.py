"""Ticket 14: de bot rekent de MLP-correctie van ticket 13 fase 2a uit (geen torch nodig)."""
import json
import random

import chess
import pytest

from fiveaichess.trainingsdata.dataset import _mg_vector
from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics.middlegame import evaluate_middlegame

NAMES = list(cfg.MG_WEIGHTS) + ["tempo"]
HIDDEN = 5


def correction_json(path, seed=0, lineair=None):
    rng = random.Random(seed)
    current = {**cfg.MG_WEIGHTS, "tempo": cfg.MG_TEMPO}
    data = {"kenmerken": NAMES, "scale": [rng.uniform(0.5, 3) for _ in NAMES],
            "lineair_cp": lineair or current,
            "hidden_gewicht": [[rng.gauss(0, 1) for _ in NAMES] for _ in range(HIDDEN)],
            "hidden_bias": [rng.gauss(0, 1) for _ in range(HIDDEN)],
            "out_gewicht": [rng.gauss(0, 20) for _ in range(HIDDEN)], "out_bias": 3.0, "meta": {}}
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def reference_eval_white(board, data):
    """Het model uit train_middenspel.py (ResidualEvalModel), uit de json en de trainingskenmerken: eval vanuit wit."""
    vec = _mg_vector(board)
    x = [vec[k] for k in cfg.MG_WEIGHTS] + [1.0 if board.turn == chess.WHITE else -1.0]
    f = [v / s for v, s in zip(x, data["scale"])]

    def g(f):
        h = [max(0.0, sum(w * v for w, v in zip(row, f)) + b) for row, b in zip(data["hidden_gewicht"], data["hidden_bias"])]
        return sum(w * v for w, v in zip(data["out_gewicht"], h)) + data["out_bias"]
    return sum(data["lineair_cp"][k] * v for k, v in zip(NAMES, x)) + (g(f) - g([-v for v in f])) / 2


def boards(n=8):
    rng, result = random.Random(3), []
    for i in range(n):
        board = chess.Board()
        for _ in range(8 + i):  # 8 tot 15 halve zetten: wisselend wit of zwart aan zet
            board.push(rng.choice(list(board.legal_moves)))
        result.append(board)
    return result


@pytest.fixture
def with_correction(tmp_path, monkeypatch):
    data = correction_json(tmp_path / "mg_correctie_2a_v1.json")
    monkeypatch.setattr(cfg, "MG_CORRECTION", None)  # de monkeypatch zet dit na de test terug
    monkeypatch.setattr(cfg, "MG_CORRECTION_FILE", None)
    cfg.load_mg_correction(tmp_path / "mg_correctie_2a_v1.json")
    return data


def test_bot_matches_the_trained_model_for_both_colours(with_correction):
    for board in boards():
        sign = 1 if board.turn == chess.WHITE else -1
        assert evaluate_middlegame(board) == pytest.approx(sign * reference_eval_white(board, with_correction), abs=1e-6)


def test_mirrored_position_gets_the_same_value(with_correction):
    for board in boards():
        assert evaluate_middlegame(board) == pytest.approx(evaluate_middlegame(board.mirror()), abs=1e-6)


def test_without_correction_nothing_changes(with_correction, monkeypatch):
    board = boards()[2]
    with_value = evaluate_middlegame(board)
    cfg.load_mg_correction("geen")
    assert cfg.MG_CORRECTION is None
    assert evaluate_middlegame(board) != pytest.approx(with_value)


def test_correction_for_other_linear_weights_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "MG_CORRECTION", None)
    other = {**cfg.MG_WEIGHTS, "tempo": cfg.MG_TEMPO, "bishop_pair": cfg.MG_WEIGHTS["bishop_pair"] + 5}
    correction_json(tmp_path / "c.json", lineair=other)
    with pytest.raises(ValueError, match="bishop_pair"):
        cfg.load_mg_correction(tmp_path / "c.json")
    assert cfg.MG_CORRECTION is None


def test_pointer_gives_the_correction_only_with_the_pointers_own_weights(tmp_path, monkeypatch):
    pointer = tmp_path / "actief.json"
    pointer.write_text(json.dumps({"lineair": "mg_lineair_v1.json", "mlp": "c.json"}), encoding="utf-8")
    monkeypatch.delenv("FIVEAICHESS_MG_WEIGHTS")
    monkeypatch.delenv("FIVEAICHESS_MG_CORRECTIE", raising=False)
    assert cfg.correction_file_to_load(pointer) == str(tmp_path / "c.json")
    monkeypatch.setenv("FIVEAICHESS_MG_WEIGHTS", "ander.json")  # eigen gewichten: de correctie van de wijzer niet
    assert cfg.correction_file_to_load(pointer) is None
    monkeypatch.setenv("FIVEAICHESS_MG_CORRECTIE", "c2.json")  # tenzij je er zelf een opgeeft
    assert cfg.correction_file_to_load(pointer) == "c2.json"
    monkeypatch.setenv("FIVEAICHESS_MG_CORRECTIE", "geen")
    assert cfg.correction_file_to_load(pointer) is None


def test_set_active_correction_keeps_the_weights_and_checks_they_match(tmp_path):
    weights = tmp_path / "mg_weights_v1.json"
    weights.write_text(json.dumps({"gewichten": {**cfg.MG_WEIGHTS, "tempo": cfg.MG_TEMPO}}), encoding="utf-8")
    good = tmp_path / "mg_correctie_2a_v1.json"
    correction_json(good)
    with pytest.raises(ValueError, match="gewichten actief"):
        cfg.set_active_mg_correction(good)  # nog geen actief.json
    cfg.set_active_mg_weights(weights)
    cfg.set_active_mg_correction(good)
    assert json.loads((tmp_path / "actief.json").read_text()) == {"lineair": "mg_weights_v1.json", "mlp": good.name}
    bad = tmp_path / "mg_correctie_2a_v2.json"
    correction_json(bad, lineair={**cfg.MG_WEIGHTS, "tempo": cfg.MG_TEMPO + 9})
    with pytest.raises(ValueError, match="andere lineaire"):
        cfg.set_active_mg_correction(bad)
    cfg.set_active_mg_weights(weights)  # nieuwe lineaire lijn: de oude correctie hoort er niet meer bij
    assert "mlp" not in json.loads((tmp_path / "actief.json").read_text())
