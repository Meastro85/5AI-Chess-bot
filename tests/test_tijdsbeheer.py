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
    assert a._time_budget(MG, CLOCK) == pytest.approx(60 / (cfg.TIME_GAME_MOVES - 1) * cfg.TIME_FACTOR_MG)
    assert a._time_budget(EG, CLOCK) == pytest.approx(60 / (cfg.TIME_GAME_MOVES - 1) * cfg.TIME_FACTOR_EG)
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

# --- dynamisch tijdsbeheer (spec_tijdsbeheer_dynamisch): nagebootste klok en zoekgeschiedenis
from types import SimpleNamespace  # noqa: E402

from fiveaichess.agents import chess_agent as ca  # noqa: E402

E4, D4 = chess.Move.from_uci("e2e4"), chess.Move.from_uci("d2d4")
SOFT, HARD = 10.0, 30.0


def run(monkeypatch, history, soft=SOFT, hard=HARD, dt=1.0, timeout_at=None):
    """Elke diepte duurt dt nagebootste seconden; history[d-1] = (zet, score vanuit wit) op diepte d."""
    now = [0.0]
    monkeypatch.setattr(ca, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    a = agent()

    def fake_search(board, depth, first_move=None):
        if depth == timeout_at:
            raise ca.SearchTimeout
        now[0] += dt
        return history[min(depth, len(history)) - 1]

    a._search_root = fake_search
    move = a._iterative_deepening(chess.Board(), 30, soft, hard)
    return a, move, now[0]


def test_stable_best_move_stops_earlier_than_unstable(monkeypatch):
    stable, *_ = run(monkeypatch, [(E4, 0.0)])
    unstable, *_ = run(monkeypatch, [(E4 if d % 2 else D4, 0.0) for d in range(40)])
    assert stable.last_depth == 6 and unstable.last_depth == 13  # 0,6 * 10 s resp. 1,3 * 10 s


def test_score_drop_extends_but_never_past_hard(monkeypatch):
    flat, *_ = run(monkeypatch, [(E4, 0.0)])
    falling = [(E4, -float(d)) for d in range(1, 40)]  # wit verliest elke diepte 1 pion
    a, _, t = run(monkeypatch, falling)
    assert a.last_depth > flat.last_depth
    a, _, t = run(monkeypatch, [(E4 if d % 2 else D4, -float(d)) for d in range(1, 40)], hard=12.0)
    assert t <= 12.0 and a.last_depth == 10  # geen diepte die niet meer past


def test_black_score_drop_is_measured_from_own_side():
    assert ChessAgent._soft_scale(4, 0.5) == pytest.approx(0.6 * 1.3)
    assert ChessAgent._soft_scale(4, 0.7) == pytest.approx(0.6 * 1.5)
    assert ChessAgent._soft_scale(4, -2.0) == pytest.approx(0.6)  # score stijgt: geen verlenging


def test_mate_stops_search(monkeypatch):
    a, move, _ = run(monkeypatch, [(E4, 0.0), (E4, 0.0), (D4, ca.MATE_SCORE)])
    assert a.last_depth == 3 and a.last_mate_found and move == D4


def test_hard_limit_plays_last_completed_depth(monkeypatch):
    a, move, _ = run(monkeypatch, [(E4, 0.0), (E4, 0.0), (D4, 0.0), (E4, 0.0)], timeout_at=4)
    assert a.last_depth == 3 and move == D4


def test_single_legal_move_returned_without_search(monkeypatch):
    monkeypatch.setattr(cfg, "TIME_DYNAMIC", True)
    board = chess.Board("k7/8/8/8/8/8/q7/K1r5 w - - 0 1")  # wit staat schaak
    assert board.legal_moves.count() == 1
    a = agent()
    a._search_root = lambda *args, **kw: pytest.fail("mag niet zoeken")
    assert a.calculate_move(board, CLOCK) in board.legal_moves


@pytest.mark.parametrize("wtime", [2_000, 2_001, 5_000, 60_000, 3_600_000])
@pytest.mark.parametrize("winc", [0, 1_000, 60_000])
def test_hard_never_above_clock_limit(monkeypatch, wtime, winc):
    monkeypatch.setattr(cfg, "TIME_DYNAMIC", True)
    a = agent(limit=1e9)
    c = {"wtime": wtime, "winc": winc}
    hard = a._hard_budget(a._time_budget(MG, c), MG, c)
    assert hard is not None and hard <= 0.9 * wtime / 1000 - ca.SAFETY_MARGIN


def test_low_time_and_switch_off_use_old_behaviour(monkeypatch):
    a = agent()
    monkeypatch.setattr(cfg, "TIME_DYNAMIC", True)
    assert a._hard_budget(0.1, MG, {"wtime": 1_999}) is None  # laag-tijdmodus
    assert a._hard_budget(0.1, MG, {"movetime": 1000}) is None
    monkeypatch.setattr(cfg, "TIME_DYNAMIC", False)
    assert a._hard_budget(1.0, MG, CLOCK) is None


def test_expected_moves_to_go_follows_the_move_number_and_share_cap_applies():
    a = agent(limit=1e9)
    late = chess.Board()
    late.fullmove_number = 11  # zoals in partij 36
    assert a._time_budget(late, {"wtime": 190_000}) == pytest.approx(190 / (cfg.TIME_GAME_MOVES - 11) * cfg.TIME_FACTOR_MG)
    late.fullmove_number = cfg.TIME_GAME_MOVES  # ondergrens 20 zetten
    assert a._time_budget(late, {"wtime": 100_000}) == pytest.approx(100 / 20 * cfg.TIME_FACTOR_MG)
    # plafond: een grote increment mag geen 8 % van de klok overschrijden, wel met movestogo van de GUI
    assert a._time_budget(late, {"wtime": 100_000, "winc": 30_000}) == pytest.approx(cfg.TIME_MAX_SHARE * 100)
    assert a._time_budget(late, {"wtime": 100_000, "winc": 30_000, "movestogo": 20}) > cfg.TIME_MAX_SHARE * 100


def test_clock_lasts_through_sixty_moves():
    """Simulatie: elke zet kost het volledige budget (slechtste geval); na zet 60 is er nog klok over."""
    a, board, clock = agent(limit=1e9), chess.Board(), 190.0
    for n in range(11, 61):
        board.fullmove_number = n
        clock -= a._time_budget(board, {"wtime": int(clock * 1000)})
    assert clock > 5
