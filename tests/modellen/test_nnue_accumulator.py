"""Spec 12, stap 7: de accumulator geeft na elke zet dezelfde koppen als een volledige herberekening."""
import random

import chess
import pytest

np = pytest.importorskip("numpy")

from fiveaichess.heuristics.nnue import NnueNet  # noqa: E402
from tests.modellen.test_nnue_bot import nnue_json  # noqa: E402
from fiveaichess.heuristics.gewichten_json import read_model  # noqa: E402

# rokade aan beide kanten, en passant, promotie met slag
FENS = ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1", "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        "1r4k1/P7/8/8/8/8/6K1/8 w - - 0 1", chess.STARTING_FEN)


def test_accumulator_volgt_volledige_berekening(tmp_path):
    net = NnueNet(read_model(nnue_json(tmp_path)))
    rng = random.Random(1)
    for fen in FENS * 5:
        board = chess.Board(fen)
        net.reset(board)
        for _ in range(60):
            moves = list(board.legal_moves)
            if not moves:
                break
            net.push(board, rng.choice(moves))
            assert net.heads(board) == pytest.approx(net.heads(board.copy()), abs=1e-3)  # copy() = ander bord: volledig
        while board.move_stack:
            net.pop(board)
            assert net.heads(board) == pytest.approx(net.heads(board.copy()), abs=1e-3)


def test_zet_buiten_de_accumulator_valt_terug_op_volledig(tmp_path):
    net = NnueNet(read_model(nnue_json(tmp_path)))
    board = chess.Board()
    net.reset(board)
    board.push(chess.Move.from_uci("e2e4"))  # niet via net.push
    assert net.heads(board) == pytest.approx(net.heads(board.copy()), abs=1e-6)
