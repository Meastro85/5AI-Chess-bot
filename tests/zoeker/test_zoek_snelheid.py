"""Spec zoeklus snelheid: de snellere zoeklus rekent hetzelfde (referentie), vindt mat, pat en herhaling nog en orden zetten goed."""
import importlib.util
import json
from pathlib import Path

import chess
import pytest

from fiveaichess.agents.chess_agent import MATE_SCORE, ChessAgent
from fiveaichess.heuristics import config as cfg
from fiveaichess.utilities.material_utility import MaterialUtility

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("zoek_referentie", ROOT / "scripts" / "benchmark" / "zoek_referentie.py")
zoek_referentie = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(zoek_referentie)
REF = json.loads((ROOT / "tests" / "zoeker" / "zoek_referentie.json").read_text(encoding="utf-8"))


def agent(depth=3):
    return ChessAgent(MaterialUtility(), 5.0, depth=depth, seed=1, use_quiescence=True)


def test_equals_reference_with_switch_off(monkeypatch):
    monkeypatch.setattr(cfg, "ZOEK_SNEL", False)
    for r, n in zip(REF["stellingen"], zoek_referentie.meet(REF["diepte"])):
        assert (n["zet"], n["score"], n["knopen"]) == (r["zet"], r["score"], r["knopen"]), r["fen"]


def test_same_score_as_reference_with_switch_on(monkeypatch):
    monkeypatch.setattr(cfg, "ZOEK_SNEL", True)  # de zet mag bij gelijke score anders zijn
    for r, n in zip(REF["stellingen"], zoek_referentie.meet(REF["diepte"])):
        assert n["score"] == r["score"], r["fen"]


@pytest.mark.parametrize("snel", [False, True])
def test_finds_shortest_mate(monkeypatch, snel):
    monkeypatch.setattr(cfg, "ZOEK_SNEL", snel)
    a = agent(3)
    assert a.calculate_move(chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")) == chess.Move.from_uci("a1a8")
    assert a._last_root_score == MATE_SCORE + 2  # mat in 1: de kortste mat is de extreemste score
    assert agent(3).calculate_move(chess.Board("kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1")) == chess.Move.from_uci("a1a6")  # mat in 2


def test_stalemate_and_insufficient_material_are_draws_inside_the_tree():
    a = agent()
    assert a.minimax(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), 2, float("-inf"), float("inf")) == 0.0  # pat
    assert a.minimax(chess.Board("4k3/8/8/8/8/8/8/4K1N1 w - - 0 1"), 2, float("-inf"), float("inf")) == 0.0  # K+N tegen K


def test_repetition_key_is_unchanged_and_skipped_when_impossible():
    b = chess.Board()
    for m in ("g1f3", "g8f6", "f3g1", "f6g8"):
        b.push_uci(m)
    assert agent()._tt_key(b)[1] is True  # beginstelling voor de tweede keer
    b.push_uci("e2e4")
    assert agent()._tt_key(b)[1] is False
    fresh = chess.Board()
    fresh.is_repetition = lambda *_: pytest.fail("halfmove_clock < 4: herhaling onmogelijk")
    assert agent()._tt_key(fresh)[1] is False


def test_staged_moves_are_a_legal_ordered_permutation_and_ignore_an_illegal_tt_move():
    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    a = agent()
    a._root_depth = 3
    moves = list(b.legal_moves)
    for tt in (chess.Move.from_uci("a1a8"), chess.Move.from_uci("f1b5"), None):  # onwettig, wettig, geen
        staged = list(a._staged_moves(b, tt, 2, list(moves)))
        assert sorted(staged, key=str) == sorted(moves, key=str)  # elke zet precies één keer, geen onwettige
        rest = staged[1:] if tt in moves else staged
        scores = [a._move_score(b, m, None, ()) for m in rest]
        assert scores == sorted(scores, reverse=True)  # slagen en promoties vóór de rest
        if tt in moves:
            assert staged[0] == tt
