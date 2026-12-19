"""Ticket 13 fase 2b, stap 5 en 6: het cnn rekent in de bot (zonder torch) en stuurt de denktijd."""
import json
import random

import chess
import pytest

np = pytest.importorskip("numpy")

from fiveaichess.agents.chess_agent import ChessAgent  # noqa: E402
from fiveaichess.heuristics import config as cfg  # noqa: E402
from fiveaichess.heuristics import netwerk  # noqa: E402
from fiveaichess.heuristics.netwerk import CnnNet, _conv  # noqa: E402

NAMES = list(cfg.MG_WEIGHTS) + ["tempo"]


def naive_conv(x, w, b, pad):
    out_ch, in_ch, k, _ = w.shape
    out = np.zeros((out_ch, 8, 8))
    for o in range(out_ch):
        for r in range(8):
            for c in range(8):
                total = b[o]
                for ch in range(in_ch):
                    for i in range(k):
                        for j in range(k):
                            rr, cc = r + i - pad, c + j - pad
                            if 0 <= rr < 8 and 0 <= cc < 8:
                                total += w[o, ch, i, j] * x[ch, rr, cc]
                out[o, r, c] = total
    return out


def test_conv_matches_a_plain_loop_for_3x3_and_1x1():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 8, 8)).astype(np.float32)
    for k, pad in ((3, 1), (1, 0)):
        w, b = rng.normal(size=(4, 3, k, k)).astype(np.float32), rng.normal(size=4).astype(np.float32)
        assert np.allclose(_conv(x, w, b, pad), naive_conv(x, w, b, pad), atol=1e-4)


def cnn_json(median=25.0, seed=0, channels=4, hidden=8):
    rng = np.random.default_rng(seed)
    r = lambda *shape: rng.normal(scale=0.3, size=shape).tolist()  # noqa: E731
    conv = lambda name, i, o, k, act, **extra: {"naam": name, "soort": "conv", "in": i, "uit": o, "kernel": k, "padding": k // 2,
                                                 "activatie": act, "gewicht": r(o, i, k, k), "bias": r(o), **extra}
    lin = lambda name, i, o, act: {"naam": name, "soort": "linear", "in": i, "uit": o, "activatie": act, "gewicht": r(o, i), "bias": r(o)}
    lagen = [conv("conv1", 17, channels, 3, "relu"), conv("conv2", channels, channels, 3, "relu"),
             conv("conv3", channels, channels, 3, "relu", residueel_op="conv1"), conv("conv4", channels, 8, 1, "relu"),
             lin("layer1", 8 * 64 + 23, hidden, "relu"), lin("layer_cp", hidden, 1, None), lin("layer_diepte", hidden, 1, None)]
    return {"formaat": 2, "model": "cnn", "versie": 1, "vorige": None, "kenmerken": NAMES, "scale": [1.5] * 23,
            "gewichten": {**cfg.MG_WEIGHTS, "tempo": cfg.MG_TEMPO}, "lagen": lagen, "uitvoer": ["cp", "diepte"],
            "hyperparameters": {}, "resultaat": {}, "meta": {"diepte_mediaan": median}}


def boards(n=6):
    rng, result = random.Random(1), []
    for i in range(n):
        board = chess.Board()
        for _ in range(4 + 3 * i):
            board.push(rng.choice(list(board.legal_moves)))
        result.append(board)
    return result


def test_depth_is_bounded_and_the_same_for_a_mirrored_position():
    net = CnnNet(cnn_json())
    for board in boards():
        d = net.predict_depth(board)
        assert 0 < d < 50 and d == pytest.approx(net.predict_depth(board.mirror()), abs=1e-3)


def test_net_with_wrong_layers_is_refused():
    data = cnn_json()
    data["lagen"].pop()
    with pytest.raises(ValueError, match="lagen"):
        CnnNet(data)


def test_load_and_pointer_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "MG_CNN", None)
    monkeypatch.setattr(cfg, "MG_CNN_FILE", None)
    (tmp_path / "mg_cnn_v1.json").write_text(json.dumps(cnn_json()))
    cfg.load_mg_cnn(tmp_path / "mg_cnn_v1.json")
    assert isinstance(cfg.MG_CNN, CnnNet) and cfg.MG_CNN_FILE.endswith("mg_cnn_v1.json")
    cfg.load_mg_cnn("geen")
    assert cfg.MG_CNN is None
    (tmp_path / "zonder.json").write_text(json.dumps(cnn_json(median=None)))
    with pytest.raises(ValueError, match="diepte_mediaan"):
        cfg.load_mg_cnn(tmp_path / "zonder.json")
    other = cnn_json()
    other["gewichten"]["tempo"] += 5
    (tmp_path / "ander.json").write_text(json.dumps(other))
    cfg.load_mg_cnn(tmp_path / "ander.json")  # spec 10: alleen voor de diepte, dan telt de lineaire lijn niet
    monkeypatch.setattr(cfg, "MG_CNN_EVAL", True)  # als evaluatie hoort de cp-correctie wel bij één lijn
    with pytest.raises(ValueError, match="tempo"):
        cfg.load_mg_cnn(tmp_path / "ander.json")
    monkeypatch.setattr(cfg, "MG_CNN_EVAL", False)
    pointer = tmp_path / "actief.json"
    pointer.write_text(json.dumps({"lineair": "x.json", "cnn": "mg_cnn_v1.json"}))
    monkeypatch.delenv("FIVEAICHESS_MG_WEIGHTS")
    monkeypatch.delenv("FIVEAICHESS_MG_CNN", raising=False)
    assert cfg.cnn_file_to_load(pointer) == str(tmp_path / "mg_cnn_v1.json")
    monkeypatch.setenv("FIVEAICHESS_MG_WEIGHTS", "eigen.json")  # eigen gewichten: het cnn van de wijzer niet
    assert cfg.cnn_file_to_load(pointer) is None


def test_bot_without_numpy_still_plays(monkeypatch):
    """Zonder numpy mag alleen het cnn wegvallen: de module netwerk is de enige die numpy importeert."""
    import subprocess, sys
    code = ("import sys; sys.modules['numpy'] = None; import fiveaichess.agents.chess_agent as a, chess; "
            "assert a.ChessAgent._complexity_factor(chess.Board()) == 1.0")
    assert subprocess.run([sys.executable, "-c", code], env={**__import__('os').environ, "FIVEAICHESS_MG_WEIGHTS": "geen"}).returncode == 0


class StubNet:
    median = 20.0

    def __init__(self, depth):
        self.depth = depth

    def predict_depth(self, board):
        return self.depth


def middlegame_board():
    return chess.Board("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2P1PN2/PPN2PPP/R2QKB1R w KQ - 0 8")


def test_complexity_factor_scales_time_within_the_limits(monkeypatch):
    board = middlegame_board()
    monkeypatch.setattr(cfg, "MG_CNN", None)
    assert ChessAgent._complexity_factor(board) == 1.0
    for depth, expected in ((20.0, 1.0), (30.0, 1.5), (100.0, 2.0), (1.0, 0.5)):  # begrensd op 0,5 en 2
        monkeypatch.setattr(cfg, "MG_CNN", StubNet(depth))
        assert ChessAgent._complexity_factor(board) == pytest.approx(expected)
    monkeypatch.setattr(cfg, "MG_CNN", StubNet(100.0))
    assert ChessAgent._complexity_factor(chess.Board("8/8/4k3/8/8/4K3/4P3/8 w - - 0 1")) == pytest.approx(1.0)  # eindspel: uitgefaseerd


def test_budget_follows_the_estimate_but_never_exceeds_the_clock(monkeypatch):
    agent = ChessAgent(None, 60, depth=30, timed=True)
    board = middlegame_board()
    clock = {"wtime": 60_000, "btime": 60_000}
    monkeypatch.setattr(cfg, "MG_CNN", None)
    base = agent._time_budget(board, clock)
    monkeypatch.setattr(cfg, "MG_CNN", StubNet(40.0))
    assert agent._time_budget(board, clock) == pytest.approx(base * 2.0)
    assert agent._time_budget(board, {"wtime": 1_000, "btime": 1_000}) <= 0.9
    assert agent._time_budget(board, {"movetime": 2000}) == pytest.approx(2.0 - 0.05)  # een vaste zettijd blijft precies


def test_cnn_correction_is_odd_and_the_evaluation_is_the_same_for_a_mirrored_position(monkeypatch):
    from fiveaichess.heuristics.middlegame import evaluate_middlegame
    net = CnnNet(cnn_json(seed=3))
    monkeypatch.setattr(cfg, "MG_CNN", net)
    monkeypatch.setattr(cfg, "MG_CNN_EVAL", True)
    for board in boards():
        c = net.predict_correction(board)
        assert c == pytest.approx(-net.predict_correction(board.mirror()), abs=1e-3)
        assert evaluate_middlegame(board) == pytest.approx(evaluate_middlegame(board.mirror()), abs=1e-3)
    board = boards()[3]
    monkeypatch.setattr(net, "predict_correction", lambda b: 0.0)  # de lijn met 23 kenmerken waar het cnn op getraind is
    linear = evaluate_middlegame(board)
    monkeypatch.undo()
    monkeypatch.setattr(cfg, "MG_CNN", net)
    monkeypatch.setattr(cfg, "MG_CNN_EVAL", True)
    sign = 1 if board.turn == chess.WHITE else -1
    assert evaluate_middlegame(board) == pytest.approx(linear + sign * net.predict_correction(board), abs=1e-3)
