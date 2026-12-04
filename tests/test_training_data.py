"""Tests voor ticket 12b: middenspel-data filteren, groeperen per pseudo-partij en splitsen."""
import csv
from collections import Counter

import chess
import pytest

from fiveaichess.dataset import COLUMNS, make_records, write_dataset
from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics.middlegame import evaluate_middlegame
from fiveaichess.training_data import reject_reason, split_groups

# beide kanten gerokeerd, zes lichte stukken ontwikkeld, geen winnende slag (Lxf7+ en Pxe4 zijn gedekt)
ITALIAN = "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1"
ITALIAN_H3 = "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N1P/PPP2PP1/R1BQ1RK1 b - - 0 1"  # één zet verder
KNIGHT_A3 = "r1bq1rk1/pppp1ppp/2n5/2b1p3/2B1P3/n1NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1"  # bxa3: pion slaat paard
CHECK = "4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1"
QUEEN_BISHOP = "3qkb2/5ppp/8/8/8/8/5PPP/3QKB2 w - - 0 1"  # fase 10/24: blendzone
ROOKS = "r5k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"  # eindspel


def stub(fen, fase):
    return {"fen": fen, "fase": str(fase)}


@pytest.mark.parametrize("fase, expected", [(0.40, "blendzone"), (0.50, None)])
def test_blend_zone_is_dropped(fase, expected):
    assert reject_reason(stub(ITALIAN, fase)) == expected


def test_opening_is_dropped_but_a_finished_setup_stays():
    assert reject_reason(stub(chess.STARTING_FEN, 1.0)) == "opening"
    assert reject_reason(stub(ITALIAN, 1.0)) is None


@pytest.mark.parametrize("fen", [CHECK, KNIGHT_A3])
def test_check_or_winning_capture_is_not_quiet(fen):
    assert reject_reason(stub(fen, 0.9)) == "niet_rustig"


def test_equal_or_defended_captures_stay_quiet():
    assert reject_reason(stub(ITALIAN_H3, 0.9)) is None  # Lxf2+ en Pxe4 zijn gedekt


def test_positions_one_move_apart_share_a_group():
    pytest.importorskip("numpy")
    from fiveaichess.training_data import group_positions
    g = group_positions([ITALIAN, ITALIAN_H3, ROOKS])
    assert g[0] == g[1] != g[2]


def test_split_keeps_groups_whole_and_follows_the_shares():
    groups = [i // 3 for i in range(3000)] + [5000 + i for i in range(1000)]  # groepen van 3 en losse stellingen
    parts = split_groups(groups, seed=1)
    owner = {}
    for g, p in zip(groups, parts):
        assert owner.setdefault(g, p) == p
    share = Counter(parts)
    assert share["train"] == pytest.approx(3200, abs=10)
    assert share["val"] == pytest.approx(400, abs=10)
    assert share["test"] == pytest.approx(400, abs=10)
    assert split_groups(groups, seed=1) == parts  # vaste seed: dezelfde split


def test_prepare_filters_adds_tempo_and_reproduces_the_evaluation(tmp_path):
    pytest.importorskip("numpy")
    from fiveaichess.training_data import prepare
    fens = [ITALIAN, ITALIAN_H3, chess.STARTING_FEN, KNIGHT_A3, QUEEN_BISHOP, ROOKS]
    rows = [{"fen": f, "cp": 50, "mate": None, "depth": 25} for f in fens]
    write_dataset(make_records(rows, "wit"), tmp_path / "in", per_kind=100)
    result = prepare(tmp_path / "in", tmp_path / "klaar.csv")
    assert result["tellingen"] == {"gelezen": 5, "opening": 1, "niet_rustig": 1, "blendzone": 1}
    assert result["over"] == 2 and result["groepen"] == 1

    with open(tmp_path / "klaar.csv", newline="", encoding="utf-8") as f:
        out = list(csv.DictReader(f))
    assert {r["fen"] for r in out} == {ITALIAN, ITALIAN_H3}
    assert len({r["deel"] for r in out}) == 1  # één groep, dus één deel
    for r in out:
        assert int(r["tempo"]) == (1 if r["aan_zet"] == "w" else -1)
        white_value = sum(cfg.MG_WEIGHTS[k] * float(r[k]) for k in COLUMNS["middenspel"]) + cfg.MG_TEMPO * int(r["tempo"])
        board = chess.Board(r["fen"])
        expected = evaluate_middlegame(board) * (1 if board.turn == chess.WHITE else -1)
        assert white_value == pytest.approx(expected)
