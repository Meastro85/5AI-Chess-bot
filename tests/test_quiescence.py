import random
import time

import chess
import pytest

from fiveaichess.agents.chess_agent import MATE_SCORE, MAX_QUIESCENCE_DEPTH, ChessAgent
from fiveaichess.utilities.material_utility import MaterialUtility

INF = float("inf")
MIDDLE = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


def make_agent(depth=1, quiescence=True, seed=None, timed=False):
    return ChessAgent(MaterialUtility(), 5.0, depth=depth, seed=seed, timed=timed,
                      use_quiescence=quiescence)


def q(agent, fen, alpha=-INF, beta=INF, depth=MAX_QUIESCENCE_DEPTH):
    return agent.quiescence_search(chess.Board(fen), alpha, beta, depth)


def uci(moves):
    return [m.uci() for m in moves]


# --- ticket 8, TODO 1: _capture_moves ---

def test_capture_moves_are_only_captures():
    board = chess.Board(MIDDLE)
    moves = make_agent()._capture_moves(board)
    assert sorted(uci(moves)) == ["c4f7", "f3e5"]


def test_capture_moves_empty_in_start_position():
    assert make_agent()._capture_moves(chess.Board()) == []


def test_capture_moves_ordered_biggest_victim_first():
    board = chess.Board("4k3/8/8/4q3/3p4/5N2/8/6K1 w - - 0 1")
    assert uci(make_agent()._capture_moves(board)) == ["f3e5", "f3d4"]  # dame voor pion


def test_capture_moves_include_en_passant():
    board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    assert uci(make_agent()._capture_moves(board)) == ["e5d6"]


# --- ticket 8, TODO 2: quiescence_search ---

def test_quiet_position_gives_stand_pat():
    agent = make_agent()
    assert q(agent, chess.STARTING_FEN) == 0
    assert q(agent, "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1") == 1  # alleen een witte pion


def test_free_pawn_is_taken():
    # stand pat 0, maar exd5 wint een pion
    assert q(make_agent(), "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1") == 1


def test_hanging_queen_white():
    # stand pat -4 (toren tegen dame), maar Rxd5 geeft +5
    assert q(make_agent(), "4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1") == 5


def test_hanging_queen_black():
    # gespiegeld: stand pat +4, maar Rxd5 geeft -5
    assert q(make_agent(), "3rk3/8/8/3Q4/8/8/8/4K3 b - - 0 1") == -5


def test_protected_pawn_is_not_taken_white():
    # stand pat 7; Qxd5 exd5 zou -1 geven, dus wit weigert (stand pat)
    assert q(make_agent(), "4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1") == 7


def test_protected_pawn_is_not_taken_black():
    # stand pat -7; Qxd4 exd4 zou +1 geven, dus zwart weigert
    assert q(make_agent(), "4k3/3q4/8/8/3P4/4P3/8/4K3 b - - 0 1") == -7


def test_capture_that_mates_is_seen():
    assert q(make_agent(), "r5k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1") >= MATE_SCORE  # Rxa8#
    assert q(make_agent(), "r3k3/8/8/8/8/8/5PPP/R5K1 b - - 0 1") <= -MATE_SCORE  # Rxa1#


def test_depth_zero_returns_stand_pat():
    # er is een slag mogelijk, maar met depth 0 mag er niet meer gezocht worden
    assert q(make_agent(), "4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1", depth=0) == -4


def test_stand_pat_cutoff_white():
    # stand pat (-4) >= beta (-10): meteen teruggeven, alleen de eigen knoop geteld
    agent = make_agent()
    agent.nodes = 0
    value = q(agent, "4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1", beta=-10)
    assert value >= -10
    assert agent.nodes == 1


def test_stand_pat_cutoff_black():
    # stand pat (+4) <= alpha (10): meteen teruggeven
    agent = make_agent()
    agent.nodes = 0
    value = q(agent, "3rk3/8/8/3Q4/8/8/8/4K3 b - - 0 1", alpha=10)
    assert value <= 10
    assert agent.nodes == 1


def test_board_is_unchanged_after_quiescence():
    board = chess.Board(MIDDLE)
    fen = board.fen()
    make_agent().quiescence_search(board, -INF, INF, MAX_QUIESCENCE_DEPTH)
    assert board.fen() == fen


def test_terminates_in_position_with_many_captures():
    fen = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 9"
    agent = make_agent()
    agent.nodes = 0
    value = q(agent, fen)
    assert abs(value) < 100
    assert agent.nodes < 2000


def reference_quiescence(board, util, depth):
    """Referentie: dezelfde zoektocht zonder alpha-beta."""
    if board.is_checkmate():
        return -MATE_SCORE if board.turn == chess.WHITE else MATE_SCORE
    stand_pat = util.board_value(board)
    if depth == 0:
        return stand_pat
    scores = [stand_pat]
    for move in list(board.legal_moves):
        if board.is_capture(move):
            board.push(move)
            scores.append(reference_quiescence(board, util, depth - 1))
            board.pop()
    return max(scores) if board.turn == chess.WHITE else min(scores)


def test_alpha_beta_quiescence_equals_reference():
    rng = random.Random(11)
    util = MaterialUtility()
    agent = make_agent()
    checked = 0
    while checked < 15:
        board = chess.Board()
        for _ in range(rng.randint(6, 24)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if board.is_game_over() or board.is_stalemate():
            continue
        mine = agent.quiescence_search(board, -INF, INF, 4)
        mine = max(-MATE_SCORE, min(MATE_SCORE, mine))  # de diepte-term bij mat negeren
        assert mine == reference_quiescence(board, util, 4)
        checked += 1


# --- ticket 8, TODO 3: de aansluiting op minimax ---

def test_quiescence_is_off_by_default():
    assert ChessAgent(MaterialUtility(), 5.0).use_quiescence is False


def test_depth_one_without_quiescence_grabs_protected_pawn():
    # het horizoneffect: Qxd5?? ziet de terugslag niet
    board = chess.Board("4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1")
    assert make_agent(1, quiescence=False).calculate_move(board) == chess.Move.from_uci("d2d5")


def test_depth_one_with_quiescence_does_not_grab_protected_pawn():
    board = chess.Board("4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1")
    assert make_agent(1).calculate_move(board) != chess.Move.from_uci("d2d5")


def test_depth_one_with_quiescence_takes_free_queen():
    board = chess.Board("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1")
    assert make_agent(1).calculate_move(board) == chess.Move.from_uci("d1d5")


def test_still_finds_mate_in_one_with_quiescence():
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    assert make_agent(2).calculate_move(board) == chess.Move.from_uci("a1a8")


def test_no_captures_on_horizon_gives_same_score():
    # zonder slagen op de horizon mag quiescence de score niet veranderen
    board = chess.Board()
    a = make_agent(2, quiescence=True, seed=1)
    b = make_agent(2, quiescence=False, seed=1)
    assert a.minimax(board, 2, -INF, INF) == b.minimax(board, 2, -INF, INF)


def test_timed_search_with_quiescence_respects_the_clock():
    board = chess.Board(MIDDLE)
    agent = make_agent(8, seed=1, timed=True)
    start = time.perf_counter()
    move = agent.calculate_move(board, {"movetime": 300})
    assert time.perf_counter() - start < 1.0
    assert move in board.legal_moves
    assert agent.last_depth >= 1