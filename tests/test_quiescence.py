"""Tests voor ticket 8: quiescence-search.

Conventie: quiescence_search geeft, net als minimax, scores vanuit wit gezien
terug (wit = positief), met een venster (alpha, beta) vanuit wit gezien.
"""
import random
import time

import chess
import pytest

from fiveaichess.agents.chess_agent import (
    MATE_SCORE,
    MAX_QUIESCENCE_DEPTH,
    ChessAgent,
    SearchTimeout,
)
from fiveaichess.utilities.material_utility import MaterialUtility

INF = float("inf")


def make_agent(depth=2, seed=None, use_quiescence=False):
    return ChessAgent(
        MaterialUtility(), 5.0, depth=depth, seed=seed, use_quiescence=use_quiescence
    )


def q(agent, fen, depth=8):
    """Quiescence-waarde (vanuit wit) met een volledig venster."""
    return agent.quiescence_search(chess.Board(fen), -INF, INF, depth)


def reference_quiescence(board, util, depth):
    """Trage referentie zonder alpha-beta. Scores zijn vanuit wit."""
    if board.is_checkmate():
        return -MATE_SCORE if board.turn == chess.WHITE else MATE_SCORE
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    if board.is_check() and board.is_repetition(3):
        return 0

    stand_pat = util.board_value(board)
    if board.is_check():
        values = []
        for move in list(board.legal_moves):
            board.push(move)
            values.append(reference_quiescence(board, util, depth - 1))
            board.pop()
        return max(values) if board.turn == chess.WHITE else min(values)

    captures = [m for m in board.legal_moves if board.is_capture(m)]
    if depth <= 0 or not captures:
        return stand_pat
    values = []
    for move in captures:
        board.push(move)
        values.append(reference_quiescence(board, util, depth - 1))
        board.pop()
    if board.turn == chess.WHITE:
        return max(stand_pat, max(values))
    return min(stand_pat, min(values))


# --- _capture_moves ----------------------------------------------------------

def test_capture_moves_empty_at_start():
    assert make_agent()._capture_moves(chess.Board()) == []


def test_capture_moves_only_captures():
    board = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    moves = make_agent()._capture_moves(board)
    assert moves == [chess.Move.from_uci("e4d5")]


def test_capture_moves_best_victim_first():
    # Pion d4 en loper e5... witte paard f3 kan dame e5 en pion d4 slaan
    board = chess.Board("4k3/8/8/4q3/3p4/5N2/8/6K1 w - - 0 1")
    moves = [m.uci() for m in make_agent()._capture_moves(board)]
    assert moves == ["f3e5", "f3d4"]


def test_capture_moves_includes_en_passant():
    board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
    moves = make_agent()._capture_moves(board)
    assert chess.Move.from_uci("e5d6") in moves


def test_capture_moves_leaves_board_unchanged():
    board = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    fen = board.fen()
    make_agent()._capture_moves(board)
    assert board.fen() == fen


# --- stand pat en slagzetten ---------------------------------------------------

def test_quiet_position_equals_static_value():
    assert q(make_agent(), chess.STARTING_FEN) == 0


def test_quiet_position_with_material_difference():
    # wit heeft een extra toren en niemand kan slaan
    assert q(make_agent(), "4k3/8/8/8/8/8/8/R3K3 w - - 0 1") == 5


def test_free_pawn_is_taken():
    assert q(make_agent(), "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1") == 1


def test_hanging_queen_white():
    assert q(make_agent(), "4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1") == 5


def test_hanging_queen_black_mirror():
    # spiegelbeeld: zwart aan zet slaat de witte dame -> -5 vanuit wit
    assert q(make_agent(), "3rk3/8/8/3Q4/8/8/8/4K3 b - - 0 1") == -5


def test_mirror_positions_give_opposite_values():
    agent = make_agent()
    board = chess.Board("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1")
    mirrored = board.mirror()
    assert agent.quiescence_search(mirrored, -INF, INF, 8) == -agent.quiescence_search(
        board, -INF, INF, 8
    )


def test_protected_pawn_is_not_taken():
    # Txd5 cxd5 verliest een toren voor een pion: de stand-pat blijft beter
    assert q(make_agent(), "4k3/8/2p5/3p4/8/8/8/3RK3 w - - 0 1") == 3


def test_protected_pawn_is_not_taken_black():
    assert q(make_agent(), "3rk3/8/8/3P4/2P5/8/8/4K3 b - - 0 1") == -3


def test_exchange_sequence_is_followed():
    # Pxd5 exd5 Dxd5: wit wint uiteindelijk een pion (twee slagen na elkaar)
    value = q(make_agent(), "4k3/8/4p3/3p4/4P3/8/8/3QK3 w - - 0 1")
    board = chess.Board("4k3/8/4p3/3p4/4P3/8/8/3QK3 w - - 0 1")
    assert value == reference_quiescence(board, MaterialUtility(), 8)


def test_depth_zero_is_stand_pat():
    assert q(make_agent(), "4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1", depth=0) == -4


def test_in_check_at_depth_zero_searches_quiet_evasions():
    class KingFileUtility:
        def __init__(self):
            self.evaluated = []

        def board_value(self, board):
            assert not board.is_check()
            self.evaluated.append(board.fen())
            return chess.square_file(board.king(chess.WHITE))

    board = chess.Board("k3r3/8/8/8/8/8/8/4K3 w - - 0 1")
    evasions = list(board.legal_moves)
    assert board.is_check()
    assert evasions
    assert all(not board.is_capture(move) for move in evasions)

    utility = KingFileUtility()
    agent = ChessAgent(utility, 5.0)
    value = agent.quiescence_search(board, -INF, INF, 0)

    assert value == 5  # Kf1/Kf2 improve on the stand-pat score of 4
    assert len(utility.evaluated) == len(evasions)


def test_capture_that_mates_is_seen():
    assert q(make_agent(), "r5k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1") == MATE_SCORE  # Rxa8#


def test_checkmated_side_to_move_is_worst():
    # zwart staat mat: voor wit is dat +MATE_SCORE
    fen = "R5k1/5ppp/8/8/8/8/8/4K3 b - - 0 1"
    assert q(make_agent(), fen) == MATE_SCORE
    # wit staat mat (spiegelbeeld): -MATE_SCORE
    mirrored = chess.Board(fen).mirror().fen()
    assert q(make_agent(), mirrored) == -MATE_SCORE


# --- venster (alpha-beta) ------------------------------------------------------

def test_beta_cutoff_returns_beta():
    # stand pat 0 >= beta -1: zoeken stopt en geeft de grens terug
    agent = make_agent()
    board = chess.Board(chess.STARTING_FEN)
    assert agent.quiescence_search(board, -INF, -1, 8) == -1


def test_alpha_is_lower_bound():
    agent = make_agent()
    board = chess.Board(chess.STARTING_FEN)
    assert agent.quiescence_search(board, 1, INF, 8) == 1


def test_window_perspective_black_to_move():
    # zelfde stelling met zwart aan zet: het venster blijft vanuit wit gezien
    agent = make_agent()
    board = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
    assert agent.quiescence_search(board, -INF, -1, 8) == -1
    assert agent.quiescence_search(board, 1, INF, 8) == 1


def test_board_unchanged_after_quiescence():
    board = chess.Board("4k3/8/2p5/3p4/8/8/8/3RK3 w - - 0 1")
    fen = board.fen()
    make_agent().quiescence_search(board, -INF, INF, 8)
    assert board.fen() == fen
    assert len(board.move_stack) == 0


def _random_positions(rng, count):
    positions = []
    while len(positions) < count:
        board = chess.Board()
        for _ in range(rng.randint(6, 40)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if board.is_game_over():
            continue
        positions.append(board)
    return positions


def test_full_window_equals_reference():
    rng = random.Random(11)
    util = MaterialUtility()
    agent = make_agent()
    for board in _random_positions(rng, 25):
        mine = agent.quiescence_search(board.copy(), -INF, INF, 4)
        assert mine == reference_quiescence(board, util, 4), board.fen()


def test_window_gives_clamped_reference():
    """Fail-hard: met een venster is het resultaat de ware waarde, begrensd
    tot [alpha, beta]."""
    rng = random.Random(5)
    util = MaterialUtility()
    agent = make_agent()
    for board in _random_positions(rng, 25):
        true_value = reference_quiescence(board, util, 4)
        alpha = rng.randint(-6, 2)
        beta = alpha + rng.randint(1, 6)
        mine = agent.quiescence_search(board.copy(), alpha, beta, 4)
        assert mine == max(alpha, min(beta, true_value)), board.fen()


# --- klok ----------------------------------------------------------------------

def test_quiescence_counts_nodes():
    agent = make_agent()
    agent.nodes = 0
    q(agent, "4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1")
    assert agent.nodes >= 2


def test_quiescence_respects_deadline():
    agent = make_agent()
    agent.nodes = 63  # de volgende _tick controleert de klok
    agent._deadline = time.perf_counter() - 1.0
    with pytest.raises(SearchTimeout):
        q(agent, "4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1")


# --- koppeling met minimax -----------------------------------------------------

def test_quiescence_is_off_by_default():
    assert make_agent().use_quiescence is False


def test_horizon_effect_without_quiescence():
    # Dxd5 lijkt een gratis pion op diepte 1, maar cxd5 wint de dame
    board = chess.Board("4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1")
    bad = chess.Move.from_uci("d1d5")
    assert make_agent(1, use_quiescence=False).calculate_move(board) == bad


def test_quiescence_avoids_horizon_blunder():
    board = chess.Board("4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1")
    bad = chess.Move.from_uci("d1d5")
    assert make_agent(1, use_quiescence=True).calculate_move(board) != bad


def test_quiescence_black_avoids_horizon_blunder():
    board = chess.Board("3qk3/8/8/8/3P4/2P5/8/4K3 b - - 0 1")
    bad = chess.Move.from_uci("d8d4")
    assert make_agent(1, use_quiescence=False).calculate_move(board) == bad
    assert make_agent(1, use_quiescence=True).calculate_move(board) != bad


def test_quiescence_still_takes_free_queen():
    board = chess.Board("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1")
    move = make_agent(1, use_quiescence=True).calculate_move(board)
    assert move == chess.Move.from_uci("d1d5")


def test_quiescence_agent_plays_legal_moves_and_keeps_board():
    rng = random.Random(3)
    agent = make_agent(2, seed=1, use_quiescence=True)
    for board in _random_positions(rng, 5):
        fen = board.fen()
        move = agent.calculate_move(board)
        assert move in board.legal_moves
        assert board.fen() == fen


def test_quiescence_depth_constant_is_sane():
    assert 1 <= MAX_QUIESCENCE_DEPTH <= 16
