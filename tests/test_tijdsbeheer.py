import chess
import pytest

from fiveaichess.agents.chess_agent import MIN_BUDGET, ChessAgent
from fiveaichess.heuristics import config as cfg
from fiveaichess.utilities.material_utility import MaterialUtility

MG = chess.Board()  # fase 1,0
BLEND = chess.Board("3qk3/8/8/8/8/8/4P3/3QKN2 w - - 0 1")  # fase 9/24 = 0,375
EG = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")  # fase 0
CLOCK = {"wtime": 60_000}


def agent(limit: float = 5.0) -> ChessAgent:
    return ChessAgent(MaterialUtility(), limit, timed=True)


def test_movetime_budget_has_no_phase_factor():
    assert agent()._time_budget(EG, {"movetime": 1000}) == pytest.approx(0.95)


def test_middlegame_gets_more_than_endgame():
    a = agent()
    assert a._time_budget(MG, CLOCK) == pytest.approx(2 * cfg.TIME_FACTOR_MG)
    assert a._time_budget(EG, CLOCK) == pytest.approx(2 * cfg.TIME_FACTOR_EG)
    assert a._time_budget(MG, CLOCK) > a._time_budget(EG, CLOCK)


def test_factor_blends_linearly_between_the_phase_limits():
    p = (cfg.EG_BLEND_FROM - 9 / 24) / (cfg.EG_BLEND_FROM - cfg.EG_BLEND_TO)
    expected = cfg.TIME_FACTOR_MG + (cfg.TIME_FACTOR_EG - cfg.TIME_FACTOR_MG) * p
    assert ChessAgent._time_factor(BLEND) == pytest.approx(expected)
    assert cfg.TIME_FACTOR_EG < ChessAgent._time_factor(BLEND) < cfg.TIME_FACTOR_MG


def test_budget_caps():
    a = agent(limit=100.0)
    assert a._time_budget(MG, {"wtime": 60_000, "movestogo": 1}) == pytest.approx(0.9 * 60)  # nooit meer dan 90 %
    assert agent()._time_budget(MG, {"wtime": 600_000, "movestogo": 1}) == 5.0  # time_limit_move
    assert agent()._time_budget(MG, {"wtime": 100}) == pytest.approx(MIN_BUDGET)


def test_next_depth_fits_uses_the_growth_estimate():
    fits = ChessAgent._next_depth_fits
    assert fits(0.1, None, 0.01) and not fits(0.1, None, 0.0)  # geen verhouding na diepte 1
    assert not fits(1.0, 0.25, 3.0) and fits(1.0, 0.25, 5.0)  # b = 4
    assert not fits(1.0, 1.0, 1.9) and fits(1.0, 1.0, 2.1)  # b ondergrens 2
    assert not fits(1.0, 0.01, 7.9) and fits(1.0, 0.01, 8.1)  # b bovengrens 8


def test_depth_one_always_finishes_with_minimal_budget():
    board = chess.Board()
    move = agent()._iterative_deepening(board.copy(stack=False), 5, budget=0.0)
    assert move in board.legal_moves
