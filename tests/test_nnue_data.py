"""Tests voor spec 10, stap 2: nnue_klaar.csv (filter, kenmerken, groepen, eindspelaandeel)."""
import csv
import random
from collections import defaultdict

import chess
import pytest

from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics.endgame import EG_KEYS, eg_weights, evaluate_game
from fiveaichess.training_data import _winning_capture

np = pytest.importorskip("numpy")
from fiveaichess.training_data import NNUE_COLUMNS, nnue_record, prepare_nnue  # noqa: E402

CHECK = "4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1"
KNIGHT_A3 = "r1bq1rk1/pppp1ppp/2n5/2b1p3/2B1P3/n1NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1"  # bxa3: winnende slag
BARE_KING = "4k3/8/8/8/8/8/8/Q3K3 w - - 0 1"


def middlegames(count=200, seed=5):
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        board = chess.Board()
        for _ in range(rng.randint(8, 30)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over():
            out.append(board.fen())
    return out


def endgames():
    """Toreneindspelen op verschillende velden: veel losse groepen met p = 1."""
    out = []
    for sq in (s for s in chess.SQUARES if chess.square_rank(s) in (2, 3, 4)):
        board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1")
        board.set_piece_at(sq, chess.Piece(chess.ROOK, chess.WHITE))
        board.set_piece_at(chess.square_mirror(sq) ^ 7, chess.Piece(chess.ROOK, chess.BLACK))
        if board.is_valid() and not board.is_check():
            out.append(board.fen())
    return out[:12]


def write(path, fens):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["fen", "cp_wit"])
        w.writeheader()
        w.writerows({"fen": fen, "cp_wit": 40 * (i % 7 - 3)} for i, fen in enumerate(fens))


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    d = tmp_path_factory.mktemp("nnue")
    write(d / "middenspel_train.csv", middlegames() + [CHECK, KNIGHT_A3, BARE_KING])
    write(d / "eindspel_test.csv", endgames())
    result = prepare_nnue(d, d / "nnue_klaar.csv")
    with open(d / "nnue_klaar.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return result, rows


def test_columns_and_filter_counts(prepared):
    result, rows = prepared
    assert tuple(rows[0]) == NNUE_COLUMNS
    assert result["tellingen"]["niet_rustig"] >= 2 and result["tellingen"]["kale_koning"] == 1


def test_no_check_and_no_winning_capture(prepared):
    for r in prepared[1]:
        board = chess.Board(r["fen"])
        assert not board.is_check() and not _winning_capture(board)


def test_no_group_in_two_parts(prepared):
    parts = defaultdict(set)
    for r in prepared[1]:
        parts[r["groep"]].add(r["deel"])
    assert all(len(p) == 1 for p in parts.values())
    assert {"train", "val", "test"} <= {r["deel"] for r in prepared[1]}


def test_at_least_30_percent_endgame_in_train(prepared):
    result, rows = prepared
    train = [r for r in rows if r["deel"] == "train"]
    assert result["eindspel_herhaald"] > 0  # de testdata heeft weinig eindspel: herhalen is nodig
    assert sum(float(r["p"]) > 0.5 for r in train) / len(train) >= 0.3


def test_columns_reproduce_the_heuristic(prepared):
    """Met de koppen op nul moet de formule uit de spec exact evaluate_game geven (zonder herhalingsterm)."""
    egw = eg_weights()
    for r in prepared[1]:
        v = {k: float(x) for k, x in r.items() if k not in ("fen", "groep", "deel")}
        lin_mg = sum(cfg.MG_WEIGHTS[k] * v[f"mg_{k}"] * (v["koningsschaal"] if k in cfg.MG_KING_KEYS else 1.0)
                     for k in cfg.MG_CHEAP_KEYS) + cfg.MG_TEMPO * v["mg_tempo"]
        lin_eg = sum(egw[k] * v[f"eg_{k}"] for k in EG_KEYS) + cfg.EG_TEMPO * v["eg_tempo"]
        eg = 0.0 if v["onvoldoende"] else (lin_eg + v["mopup"]) * v["schaal"]
        assert (1 - v["p"]) * lin_mg + v["p"] * eg == pytest.approx(evaluate_game(chess.Board(r["fen"])), abs=1e-6)


def test_label_is_from_the_side_to_move():
    fen_b = "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N1P/PPP2PP1/R1BQ1RK1 b - - 0 1"
    assert nnue_record(chess.Board(fen_b), 120.0)["cp_zet"] == -120


def test_giant_groups_are_split_per_position_and_a_fen_stays_in_one_part(tmp_path, monkeypatch):
    import fiveaichess.training_data as td
    monkeypatch.setattr(td, "NNUE_MAX_GROUP", 0.0)  # elke groep is "te groot"
    fens = middlegames(120, seed=9)
    write(tmp_path / "middenspel_train.csv", fens + fens[:5])  # dubbele stellingen
    result = prepare_nnue(tmp_path, tmp_path / "uit.csv")
    assert result["opgesplitst"] == result["over"]
    part_of = defaultdict(set)
    for r in csv.DictReader(open(tmp_path / "uit.csv", encoding="utf-8")):
        part_of[r["fen"]].add(r["deel"])
    assert all(len(p) == 1 for p in part_of.values())
    assert {"train", "val", "test"} <= set().union(*part_of.values())


def test_an_empty_part_stops_with_a_clear_error(tmp_path):
    write(tmp_path / "middenspel_train.csv", middlegames(3, seed=4))
    with pytest.raises(ValueError, match="leeg"):
        prepare_nnue(tmp_path, tmp_path / "uit.csv")


# ------------------------------------------------------------------ spec 11: volledige kenmerkset
@pytest.fixture(scope="module")
def full_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("volledig")
    write(d / "middenspel_train.csv", middlegames(200, seed=6))
    write(d / "eindspel_test.csv", endgames())
    return d


def test_full_set_columns_reproduce_the_baseline(full_dir, monkeypatch):
    prepare_nnue(full_dir, full_dir / "v.csv", kenmerken="volledig")
    monkeypatch.setattr(cfg, "MG_FULL", True)  # de bot van vóór spec 10: 23 kenmerken + eindspelmobiliteit
    egw = eg_weights()
    rows = list(csv.DictReader(open(full_dir / "v.csv", encoding="utf-8")))
    assert "mg_mob_knight" in rows[0] and "eg_mobility" in rows[0]
    for r in rows:
        v = {k: float(x) for k, x in r.items() if k not in ("fen", "groep", "deel")}
        lin_mg = sum(cfg.MG_WEIGHTS[k] * v[f"mg_{k}"] * (v["koningsschaal"] if k in cfg.MG_KING_KEYS else 1.0)
                     for k in cfg.MG_FULL_KEYS) + cfg.MG_TEMPO
        lin_eg = sum(egw[k] * v[f"eg_{k}"] for k in egw) + cfg.EG_TEMPO
        eg = 0.0 if v["onvoldoende"] else (lin_eg + v["mopup"]) * v["schaal"]
        assert (1 - v["p"]) * lin_mg + v["p"] * eg == pytest.approx(evaluate_game(chess.Board(r["fen"])), abs=1e-6)


def test_several_workers_give_the_same_file(full_dir):
    prepare_nnue(full_dir, full_dir / "een.csv", kenmerken="volledig", workers=1)
    prepare_nnue(full_dir, full_dir / "twee.csv", kenmerken="volledig", workers=2)
    assert (full_dir / "een.csv").read_bytes() == (full_dir / "twee.csv").read_bytes()
