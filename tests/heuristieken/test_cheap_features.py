"""Tests voor spec 10, stap 1: cheap_features en de pion-cache."""
import json
import random
from pathlib import Path

import chess
import pytest

from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics import middlegame as mg

W, B = chess.WHITE, chess.BLACK
# Vastgelegd met de oude _pieces_features/_pawn_features/_king_features vóór de opsplitsing.
REFERENCE = json.loads((Path(__file__).parent / "cheap_features_referentie.json").read_text(encoding="utf-8"))


def random_boards(count=30, seed=7):
    rng = random.Random(seed)
    for _ in range(count):
        board = chess.Board()
        for _ in range(rng.randint(4, 70)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        yield board


def test_the_keys_are_the_15_of_the_spec():
    assert tuple(mg.cheap_features(chess.Board(), W)) == cfg.MG_CHEAP_KEYS
    assert set(cfg.MG_CHEAP_KEYS) < set(cfg.MG_WEIGHTS)


@pytest.mark.parametrize("ref", REFERENCE, ids=lambda r: r["fen"])
def test_cheap_features_equal_the_old_functions(ref):
    board = chess.Board(ref["fen"])
    assert mg.cheap_features(board, W) == pytest.approx(ref["wit"])
    assert mg.cheap_features(board, B) == pytest.approx(ref["zwart"])


def test_pawn_cache_gives_the_same_values_also_after_clearing(monkeypatch):
    monkeypatch.setattr(mg, "PAWN_CACHE_MAX", 5)
    mg._PAWN_CACHE.clear()
    for board in random_boards():
        for color in (W, B):
            assert mg._pawn_features(board, color) == mg._pawn_features_uncached(board, color)
            assert mg._pawn_features(board, color) == mg._pawn_features_uncached(board, color)  # uit de cache
        assert len(mg._PAWN_CACHE) <= 5


@pytest.mark.parametrize("board", list(random_boards(15, seed=11)), ids=lambda b: b.fen())
def test_feature_difference_is_odd(board):
    def diff(b):
        mine, theirs = mg.cheap_features(b, b.turn), mg.cheap_features(b, not b.turn)
        return {k: mine[k] - theirs[k] for k in mine}
    assert diff(board) == pytest.approx(diff(board.mirror()))
