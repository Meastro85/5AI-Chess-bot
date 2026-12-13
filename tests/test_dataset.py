"""Tests voor ticket 12: de pijplijn van Lichess-evaluaties naar trainingsdata (zonder netwerk of download)."""
import csv
import subprocess
import sys
from pathlib import Path

import chess
import pytest

from fiveaichess.dataset import COLUMNS, META, best_per_position, check_sign, make_records, split_of, write_dataset
from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics.endgame import eg_weights, evaluate_endgame
from fiveaichess.heuristics.middlegame import evaluate_middlegame

ROOT = Path(__file__).resolve().parents[1]
W, B = chess.WHITE, chess.BLACK
MIDDLE = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ -"  # fase 1
END = "8/5k2/3r4/8/2P5/6R1/4K3/8 w - - 0 1"  # fase 4/24
# stellingen met een duidelijk materiaalverschil, wit of zwart aan zet
MATERIAL_FENS = [
    "4k3/8/8/8/8/8/8/3QK3 w - - 0 1", "4k3/8/8/8/8/8/8/3QK3 b - - 0 1",
    "3qk3/8/8/8/8/8/8/4K3 w - - 0 1", "3qk3/8/8/8/8/8/8/4K3 b - - 0 1",
    "4k3/8/8/8/8/8/PPP5/3RK3 w - - 0 1", "4k3/8/8/8/8/8/PPP5/3RK3 b - - 0 1",
    "3rk3/ppp5/8/8/8/8/8/4K3 w - - 0 1", "3rk3/ppp5/8/8/8/8/8/4K3 b - - 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
]


def row(fen, cp=50, mate=None, depth=25):
    return {"fen": fen, "cp": cp, "mate": mate, "depth": depth}


def test_best_per_position_takes_the_deepest_and_drops_repeats():
    rows = [row(MIDDLE, 10, depth=12), row(MIDDLE, 30, depth=30), row(MIDDLE, 20, depth=20), row(END, 5),
            row(MIDDLE + " 3 9", 99, depth=40)]  # dezelfde stelling met andere zetnummers, later: overslaan
    out = list(best_per_position(rows))
    assert [(r["fen"], r["cp"]) for r in out] == [(MIDDLE, 30), (END, 5)]


def test_split_is_stable_and_ignores_move_counters():
    assert split_of(MIDDLE) == split_of(MIDDLE + " 0 1") == split_of(MIDDLE + " 7 31")
    shares = [split_of(f"4k3/8/8/8/8/8/8/{c}3K3 w - - 0 1") for c in "KQRBNPkqrbnpABCDEFGH"]
    assert set(shares) <= {"train", "test"}
    many = [split_of(f"fen{i} w - -") for i in range(2000)]
    assert 0.07 < many.count("test") / 2000 < 0.13
    assert split_of(MIDDLE, test_share=1.0) == "test" and split_of(MIDDLE, test_share=0.0) == "train"


def test_check_sign_tells_white_from_side_to_move():
    white_view, mover_view = [], []
    for fen in MATERIAL_FENS:
        board = chess.Board(fen)
        diff = sum(p * (len(board.pieces(t, W)) - len(board.pieces(t, B)))
                   for t, p in ((chess.PAWN, 1), (chess.KNIGHT, 3), (chess.BISHOP, 3), (chess.ROOK, 5), (chess.QUEEN, 9)))
        white_view.append(row(fen, 100 * diff))
        mover_view.append(row(fen, 100 * (diff if board.turn == W else -diff)))
    assert check_sign(white_view)["cp_van"] == "wit"
    assert check_sign(mover_view)["cp_van"] == "aan-zet"
    assert check_sign([row(MATERIAL_FENS[0], None)])["rijen"] == 0  # rijen zonder cp tellen niet


def test_make_records_filters_and_counts_why():
    stats = {}
    rows = [row(MIDDLE, 40), row(END, 60, depth=20), row("4k3/8/8/8/8/8/8/4K3 w - - 0 1", 0),  # onvoldoende materiaal
            row("4k3/8/8/8/8/8/8/3KK3 w - - 0 1", 5),  # twee witte koningen: ongeldig bord
            row("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", None, mate=3), row("4k3/8/8/8/8/8/8/3QK3 b - - 0 1", 100, depth=10),
            row("onzin", 1), row("4k3/8/8/8/8/8/8/2QKK3 w - - 0 1", 5), row("4k3/8/8/8/8/8/8/1NN1K3 w - - 0 1", 5),
            row("4k3/8/8/8/8/8/8/2Q1K3 w - - 0 1", None), row("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -", 20, depth=19)]
    kinds = [k for k, _ in make_records(rows, "wit", stats=stats)]
    assert kinds == ["middenspel", "eindspel"]
    assert stats == {"onbruikbare_stelling": 4, "mat": 2, "te_ondiep": 2, "ongeldige_fen": 1}


def test_label_is_from_white_and_clipped():
    (kind, rec), = make_records([row(MIDDLE.replace(" w ", " b "), 5000)], "aan-zet", clip=700)
    assert rec["aan_zet"] == "b" and rec["cp_wit"] == -700  # zwart aan zet: teken omdraaien, daarna afkappen
    (_, rec), = make_records([row(MIDDLE.replace(" w ", " b "), -50)], "wit")
    assert rec["cp_wit"] == -50  # al vanuit wit: ongewijzigd
    (_, rec), = make_records([row(MIDDLE, 5000)], "wit", clip=700)
    assert rec["cp_wit"] == 700  # ook naar boven afgekapt
    (_, rec), = make_records([row(MIDDLE, -50)], "aan-zet")
    assert rec["cp_wit"] == -50  # wit aan zet: ongewijzigd


def test_phase_boundary_decides_the_kind():
    assert [k for k, _ in make_records([row(MIDDLE)], "wit", boundary=1.0)] == ["middenspel"]
    assert [k for k, _ in make_records([row(MIDDLE)], "wit", boundary=1.01)] == ["eindspel"]


FEWER_PIECES = "r2q2k1/pp3ppp/8/8/8/8/PP3PPP/R2Q1RK1 w - - 0 1"  # fase 0,58 en minder dan 4000 cp aan stukken


@pytest.mark.parametrize("turn", ["w", "b"])
@pytest.mark.parametrize("base", [MIDDLE, FEWER_PIECES])
def test_middlegame_features_reproduce_the_evaluation(turn, base):
    fen = base.replace(" w ", f" {turn} ")
    (_, rec), = make_records([row(fen)], "wit")
    board = chess.Board(fen)
    white_value = sum(cfg.MG_WEIGHTS[k] * rec[k] for k in cfg.MG_CHEAP_KEYS)  # de bot speelt op de 15 goedkope kenmerken (spec 10)
    expected = evaluate_middlegame(board) - cfg.MG_TEMPO
    assert (white_value if turn == "w" else -white_value) == pytest.approx(expected)


@pytest.mark.parametrize("fen", [END, END.replace(" w ", " b "), "7k/8/8/8/8/8/P7/K1B5 w - - 0 1",
                                 "k7/8/8/8/8/8/P7/K1B5 w - - 0 1"])  # laatste: verkeerde loper, schaal 0
def test_endgame_features_reproduce_the_evaluation(fen):
    (kind, rec), = make_records([row(fen)], "wit")
    assert kind == "eindspel"
    weights = {**eg_weights(), "mopup": 1.0}
    white_value = sum(weights[k] * rec[k] for k in weights) * rec["schaal"]
    expected = evaluate_endgame(chess.Board(fen)) - cfg.EG_TEMPO * rec["schaal"]
    assert (white_value if rec["aan_zet"] == "w" else -white_value) == pytest.approx(expected)


def test_write_dataset_files_columns_and_no_leak(tmp_path):
    boards = []
    for sq in chess.SQUARES:  # veel verschillende eindspelstellingen: toren, koningen en één pion
        b = chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")
        if b.piece_at(sq) is None and chess.square_rank(sq) not in (0, 7):
            b.set_piece_at(sq, chess.Piece(chess.PAWN, W))
            boards.append(b.fen())
    mid = [row(f, 10 + i) for i, f in enumerate(boards)]
    result = write_dataset(make_records(mid, "wit"), tmp_path, per_kind=40)
    assert result["eindspel"]["rijen"] == 40 and result["middenspel"]["rijen"] == 0
    train = list(csv.DictReader(open(tmp_path / "eindspel_train.csv", encoding="utf-8")))
    test = list(csv.DictReader(open(tmp_path / "eindspel_test.csv", encoding="utf-8")))
    assert len(train) + len(test) == 40 and test
    assert not {r["fen"] for r in train} & {r["fen"] for r in test}
    assert list(train[0]) == list(META) + list(COLUMNS['eindspel'])
    assert not (tmp_path / "middenspel_train.csv").exists()  # niets te schrijven = geen bestand


def test_cli_requires_the_sign_choice():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "maak_dataset.py")], capture_output=True, text=True)
    assert r.returncode == 2 and "--cp-van" in r.stderr
