"""Tests voor spec 10, stap 5: de NNUE in de bot (numpy, evaluate_game, exacte regels, _safe_moves, terugval)."""
import os
import random
import subprocess
import sys
from pathlib import Path

import chess
import pytest

np = pytest.importorskip("numpy")

from fiveaichess.agents.chess_agent import ChessAgent  # noqa: E402
from fiveaichess.heuristics import config as cfg  # noqa: E402
from fiveaichess.heuristics import endgame  # noqa: E402
from fiveaichess.heuristics.endgame import eg_weights, evaluate_game  # noqa: E402
from fiveaichess.heuristics.gewichten_json import latest, write_model  # noqa: E402
from fiveaichess.heuristics.opening import rank_moves  # noqa: E402
from fiveaichess.utilities.endgame_utility import EndgameUtility  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SAVED = ("MG_NNUE", "MG_NNUE_FILE", "MG_WEIGHTS", "MG_TEMPO", "EG_WEIGHTS", "EG_TEMPO", "NNUE_SET")


def nnue_json(folder, seed=0, head=5.0, mg_names=None, kenmerken="goedkoop"):
    """Een nnue-bestand met willekeurige gewichten (zonder torch); de lineaire lijnen zijn de huidige gewichten."""
    rng = np.random.default_rng(seed)
    u = lambda bound, *shape: rng.uniform(-bound, bound, shape).tolist()  # noqa: E731
    lagen = [{"naam": "layer_acc", "soort": "sparse", "in": 768, "uit": 64, "activatie": None,
              "gewicht": u(768 ** -0.5, 768, 64), "bias": u(768 ** -0.5, 64)},
             {"naam": "layer2", "soort": "linear", "in": 128, "uit": 32, "activatie": "crelu",
              "gewicht": u(128 ** -0.5, 32, 128), "bias": u(128 ** -0.5, 32)}]
    for name in ("layer_mg", "layer_eg"):
        lagen.append({"naam": name, "soort": "linear", "in": 32, "uit": 1, "activatie": None,
                      "gewicht": (rng.normal(0, head, (1, 32))).tolist(), "bias": [float(rng.normal(0, head))]})
    egw = {"mobility": cfg.EG_MOBILITY_FACTOR, **eg_weights()}
    set_mg, set_eg = cfg.NNUE_SETS[kenmerken]
    mg_names = mg_names or list(set_mg)
    body = {"invoer": {}, "kenmerken_mg": mg_names,
            "gewichten_mg": {**{k: cfg.MG_WEIGHTS[k] for k in set_mg[:-1]}, "tempo": cfg.MG_TEMPO},
            "kenmerken_eg": list(set_eg), "gewichten_eg": {**{k: egw[k] for k in set_eg[:-1]}, "tempo": cfg.EG_TEMPO},
            "lagen": lagen, "uitvoer": ["kop_mg", "kop_eg"]}
    return write_model(folder, "nnue", body, {})


@pytest.fixture
def loaded(tmp_path, monkeypatch):
    for name in SAVED:  # monkeypatch zet ze na de test terug
        monkeypatch.setattr(cfg, name, getattr(cfg, name))
    cfg.load_nnue(nnue_json(tmp_path))
    return cfg.MG_NNUE


def positions(count=50, seed=3):
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        board = chess.Board()
        for _ in range(rng.randint(4, 90)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over():
            out.append(board)
    return out


def test_numpy_heads_equal_torch_heads(tmp_path):
    torch = pytest.importorskip("torch")
    from fiveaichess.heuristics.nnue import PAD, NnueNet, indices
    from fiveaichess.heuristics.gewichten_json import read_model
    from fiveaichess.nn.models import NnueModel, save_nnue
    torch.manual_seed(5)
    model = NnueModel(torch.ones(16), torch.ones(10), torch.ones(16), torch.ones(10), nnue=True)
    for layer in (model.layer_mg, model.layer_eg):
        torch.nn.init.normal_(layer.weight, std=0.5)
        torch.nn.init.normal_(layer.bias, std=0.5)
    model.freeze()
    net = NnueNet(read_model(save_nnue(model, tmp_path, {})))
    boards = positions()
    assert {b.turn for b in boards} == {chess.WHITE, chess.BLACK}
    for board in boards:
        zet, ander = (torch.tensor([x + [PAD] * (32 - len(x))]) for x in indices(board))
        expected = [h.item() for h in model.heads(zet, ander)]
        assert net.heads(board) == pytest.approx(expected, abs=1e-4)


def test_load_sets_the_weights_from_the_file_and_checks_the_names(tmp_path, monkeypatch, loaded):
    assert cfg.MG_NNUE_FILE.endswith("nnue_v1.json") and set(cfg.EG_WEIGHTS) == set(cfg.NNUE_EG_NAMES[:-1])
    wrong = nnue_json(tmp_path, mg_names=list(cfg.NNUE_MG_NAMES[:-1]) + ["mob_knight"])
    with pytest.raises(ValueError, match="kenmerken"):
        cfg.load_nnue(wrong)


@pytest.mark.parametrize("board", positions(30, seed=9), ids=lambda b: b.fen())
def test_evaluate_game_is_the_same_for_the_mirrored_position(loaded, board):
    assert evaluate_game(board) == pytest.approx(evaluate_game(board.mirror()), abs=1e-3)


def test_the_heads_really_count(loaded, monkeypatch):
    board = positions(1, seed=1)[0]
    with_heads = evaluate_game(board)
    monkeypatch.setattr(cfg, "MG_NNUE", None)
    assert evaluate_game(board) != pytest.approx(with_heads, abs=1e-6)


def test_insufficient_material_stays_zero(loaded):
    for fen in ("8/8/4k3/8/8/2B5/8/4K3 w - - 0 1", "8/8/4k3/8/8/2N5/8/4K3 b - - 0 1"):
        assert evaluate_game(chess.Board(fen)) == 0.0


def test_opposite_bishops_still_scale_with_0_3(loaded, monkeypatch):
    board = chess.Board("4k3/4b3/4p3/8/8/4P3/4B3/4K3 w - - 0 1")  # gelijk aantal pionnen, p = 1
    scaled = evaluate_game(board)
    monkeypatch.setattr(endgame, "_scale", lambda b: 1.0)
    assert scaled == pytest.approx(cfg.EG_OPPOSITE_BISHOPS * evaluate_game(board))


def test_queen_against_king_still_drives_the_king_to_the_edge(loaded):
    centre = evaluate_game(chess.Board("8/8/8/3k4/8/8/8/Q3K3 w - - 0 1"))
    corner = evaluate_game(chess.Board("k7/8/8/8/8/8/8/Q3K3 w - - 0 1"))
    assert corner > centre > 500  # de mop-up blijft, de NNUE kan die exacte kennis niet overschrijven


def safe_profile_moves():
    """(stelling, profiel) voor de 5 openingsprofielen: wit vanuit de beginstelling, zwart na 1.e4."""
    after_e4 = chess.Board()
    after_e4.push_san("e4")
    after_d4 = chess.Board()
    after_d4.push_san("d4")
    return ([(chess.Board(), p) for p in cfg.WHITE_PROFILES] + [(after_e4, p) for p in cfg.BLACK_VS_E4]
            + [(after_d4, p) for p in cfg.BLACK_VS_D4])


def real_or_random(tmp_path, monkeypatch):
    for name in SAVED:
        monkeypatch.setattr(cfg, name, getattr(cfg, name))
    real = latest(ROOT / "fiveaichess" / "gewichten", "nnue")
    cfg.load_nnue(real or nnue_json(tmp_path))


@pytest.mark.parametrize("board, profile", safe_profile_moves(), ids=lambda x: x if isinstance(x, str) else "")
def test_safe_moves_use_the_full_evaluation_and_keep_the_profile_move(board, profile, tmp_path, monkeypatch):
    real_or_random(tmp_path, monkeypatch)  # met het echte getrainde model als het er is
    agent = ChessAgent(EndgameUtility(), 1, depth=2, seed=1, use_opening=True)
    calls = []
    monkeypatch.setattr(agent.utility, "board_value", lambda b, f=agent.utility.board_value: calls.append(1) or f(b))
    profile_move = rank_moves(board, (profile,))[0][0]
    assert profile_move in agent._safe_moves(board)
    assert calls  # de volledige evaluatie, niet meer MaterialUtility


def run_bot_config(env_extra, code="from fiveaichess.heuristics import config as c; print(c.MG_NNUE)"):
    env = {**os.environ, **env_extra}
    env.pop("FIVEAICHESS_MG_WEIGHTS", None)
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)


def test_without_nnue_file_the_bot_plays_on_with_a_warning():
    r = run_bot_config({"FIVEAICHESS_NNUE": "bestaat_niet.json"})
    assert r.returncode == 0 and r.stdout.strip() == "None" and "waarschuwing" in r.stderr


def test_without_numpy_the_bot_plays_on_with_a_warning(tmp_path):
    path = nnue_json(tmp_path)
    code = ("import sys; sys.modules['numpy'] = None\n"
            "from fiveaichess.heuristics import config as c\n"
            "from fiveaichess.heuristics.endgame import evaluate_game\n"
            "import chess; print(c.MG_NNUE, evaluate_game(chess.Board()))")
    r = run_bot_config({"FIVEAICHESS_NNUE": str(path), "FIVEAICHESS_MG_CNN": "geen"}, code)
    assert r.returncode == 0 and r.stdout.startswith("None") and "numpy" in r.stderr


@pytest.mark.parametrize("board", positions(20, seed=12), ids=lambda b: b.fen())
def test_full_nnue_file_plays_the_baseline_when_its_heads_are_zero(board, tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "MG_FULL", True)
    baseline = evaluate_game(board)  # vóór spec 10: 23 kenmerken + eindspelmobiliteit
    monkeypatch.setattr(cfg, "MG_FULL", False)
    for name in SAVED:
        monkeypatch.setattr(cfg, name, getattr(cfg, name))
    cfg.load_nnue(nnue_json(tmp_path, head=0.0, kenmerken="volledig"))
    assert cfg.NNUE_SET == "volledig"
    assert evaluate_game(board) == pytest.approx(baseline, abs=1e-3)
