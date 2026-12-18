import random
import time

import chess
import pytest

from fiveaichess.agents.chess_agent import (
    MAX_DEPTH,
    TT_EXACT,
    TT_LOWER,
    TT_UPPER,
    TTEntry,
    ChessAgent,
)
from fiveaichess.heuristics import config as cfg
from fiveaichess.utilities.material_utility import MaterialUtility


def make_agent(depth=2, seed=None, timed=False):
    return ChessAgent(MaterialUtility(), 5.0, depth=depth, seed=seed, timed=timed)


# --- Ticket 1: basisgedrag (nu ook met minimax, dus diepte 1 gelijk aan ticket 1) ---

def test_white_takes_free_queen():
    board = chess.Board("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1")
    assert make_agent(1).calculate_move(board) == chess.Move.from_uci("d1d5")


def test_black_takes_free_queen():
    board = chess.Board("3rk3/8/8/3Q4/8/8/8/4K3 b - - 0 1")
    assert make_agent(1).calculate_move(board) == chess.Move.from_uci("d8d5")


def test_returns_legal_move_and_leaves_board_unchanged():
    board = chess.Board()
    fen = board.fen()
    move = make_agent().calculate_move(board)
    assert move in board.legal_moves
    assert board.fen() == fen


# --- Ticket 2: minimax zonder snoeien ---

def test_finds_mate_in_one_white():
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    assert make_agent(2).calculate_move(board) == chess.Move.from_uci("a1a8")


def test_finds_mate_in_one_black():
    board = chess.Board("r3k3/8/8/8/8/8/5PPP/6K1 b - - 0 1")
    assert make_agent(2).calculate_move(board) == chess.Move.from_uci("a8a1")


def test_does_not_hang_queen_to_pawn():
    # Qxd5?? verliest de dame aan ...exd5; dat ziet diepte 2 wel, diepte 1 niet
    board = chess.Board("4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1")
    assert make_agent(1).calculate_move(board) == chess.Move.from_uci("d2d5")
    assert make_agent(2).calculate_move(board) != chess.Move.from_uci("d2d5")


def test_avoids_stalemate_when_winning():
    # Qc7 zou pat zijn (score 0) terwijl wit +9 voor staat
    board = chess.Board("k7/8/1K6/8/8/8/8/2Q5 w - - 0 1")
    assert make_agent(2).calculate_move(board) != chess.Move.from_uci("c1c7")


INF = float("inf")


def plain_minimax(board, depth, utility):
    """Referentie: minimax zonder snoeien (zoals ticket 2)."""
    if board.is_checkmate():
        return -(10_000 + depth) if board.turn == chess.WHITE else 10_000 + depth
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    if depth == 0:
        return utility.board_value(board)
    scores = []
    for m in list(board.legal_moves):
        board.push(m)
        scores.append(plain_minimax(board, depth - 1, utility))
        board.pop()
    return max(scores) if board.turn == chess.WHITE else min(scores)


# --- Ticket 3: alpha-beta ---

def test_alpha_beta_equals_plain_minimax():
    rng = random.Random(1)
    util = MaterialUtility()
    agent = make_agent(3)
    checked = 0
    while checked < 10:
        board = chess.Board()
        for _ in range(rng.randint(4, 24)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if board.is_game_over():
            continue
        assert agent.minimax(board, 3, -INF, INF) == plain_minimax(board, 3, util)
        checked += 1


def test_alpha_beta_gives_same_score_for_chosen_move():
    # de gekozen zet moet de minimax-waarde van de stelling hebben
    util = MaterialUtility()
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    agent = make_agent(3)
    move = agent.calculate_move(board)
    board.push(move)
    chosen = plain_minimax(board, 2, util)
    board.pop()
    best = max(
        (board.push(m), plain_minimax(board, 2, util), board.pop())[1]
        for m in list(board.legal_moves)
    )
    assert chosen == best


def test_alpha_beta_visits_fewer_nodes_start_position():
    agent = make_agent(2)
    agent.calculate_move(chess.Board())
    assert agent.nodes < 20 + 20 * 20  # ticket 2 gaf precies 420


# --- Ticket 4: zetordening ---

def test_pawn_takes_queen_before_queen_takes_queen():
    # zowel e4xd5 als Qd2xd5 slaat de dame; de pion (kleinste aanvaller) eerst
    board = chess.Board("4k3/8/8/3q4/4P3/8/3Q4/4K3 w - - 0 1")
    assert make_agent()._ordered_moves(board)[0] == chess.Move.from_uci("e4d5")


def test_bigger_victim_first():
    # Nf3 kan de dame op e5 of de pion op d4 slaan: dame eerst
    board = chess.Board("4k3/8/8/4q3/3p4/5N2/8/6K1 w - - 0 1")
    assert make_agent()._ordered_moves(board)[0] == chess.Move.from_uci("f3e5")


def test_captures_come_before_quiet_moves():
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    agent = make_agent()
    moves = agent._ordered_moves(board)
    flags = [board.is_capture(m) for m in moves]
    assert flags == sorted(flags, reverse=True)  # eerst alle True, dan alle False
    assert set(moves) == set(board.legal_moves)


def test_en_passant_is_ordered_as_pawn_capture():
    board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    ep = chess.Move.from_uci("e5d6")
    assert board.is_en_passant(ep)
    assert make_agent()._ordered_moves(board)[0] == ep


def test_tt_move_is_first_even_when_it_is_quiet():
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")
    assert make_agent(seed=1)._ordered_moves(board, move)[0] == move


def test_promotion_moves_are_ordered_before_quiet_moves():
    board = chess.Board("k7/4P3/8/8/8/8/8/4K3 w - - 0 1")
    moves = make_agent(seed=1)._ordered_moves(board)
    assert moves[0].promotion == chess.QUEEN


def test_ordering_includes_all_legal_moves_with_checking_moves():
    board = chess.Board("4k3/8/8/8/8/8/8/K2Q4 w - - 0 1")
    moves = make_agent(seed=1)._ordered_moves(board)
    assert any(board.gives_check(move) for move in moves)
    assert set(moves) == set(board.legal_moves)


def test_killer_move_precedes_other_quiet_moves():
    board = chess.Board()
    agent = make_agent(seed=1)
    killer = chess.Move.from_uci("e2e4")
    agent.killer_moves[0] = [killer]

    assert agent._ordered_moves(board, depth=0)[0] == killer


def test_quiet_cutoff_records_killer_and_history():
    board = chess.Board()
    agent = make_agent()
    move = chess.Move.from_uci("e2e4")
    agent._root_depth = 3

    agent._record_quiet_cutoff(board, move, depth=2)

    assert agent.killer_moves[1] == [move]
    assert agent._history_score(board, move) == 4


def test_ordering_does_not_change_score():
    rng = random.Random(7)
    util = MaterialUtility()
    agent = make_agent(3)
    checked = 0
    while checked < 10:
        board = chess.Board()
        for _ in range(rng.randint(4, 30)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if board.is_game_over():
            continue
        assert agent.minimax(board, 3, -INF, INF) == plain_minimax(board, 3, util)
        checked += 1


# --- Ticket 5: willekeur en instelbare diepte ---

def test_same_seed_gives_same_move():
    a = make_agent(2, seed=42).calculate_move(chess.Board())
    b = make_agent(2, seed=42).calculate_move(chess.Board())
    assert a == b


def test_different_seeds_give_different_opening_moves():
    moves = {make_agent(2, seed=s).calculate_move(chess.Board()) for s in range(20)}
    assert len(moves) > 1  # niet steeds dezelfde zet (zoals g1h3)


def test_random_choice_keeps_best_value():
    util = MaterialUtility()
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    best = max(
        (board.push(m), plain_minimax(board, 2, util), board.pop())[1]
        for m in list(board.legal_moves)
    )
    for seed in range(5):
        move = make_agent(3, seed=seed).calculate_move(board)
        board.push(move)
        assert plain_minimax(board, 2, util) == best
        board.pop()


def test_set_option_depth_and_clamp():
    agent = make_agent(2)
    agent.set_option("Depth", 3)
    assert agent.depth == 3
    agent.set_option("Depth", "4")  # UCI geeft tekst door
    assert agent.depth == 4
    agent.set_option("Depth", 99)
    assert agent.depth == MAX_DEPTH
    agent.set_option("Depth", 0)
    assert agent.depth == 1


def test_go_depth_overrides_set_depth():
    agent = make_agent(3)
    agent.calculate_move(chess.Board(), {"depth": 1})
    nodes_depth1 = agent.nodes
    agent.calculate_move(chess.Board())
    assert nodes_depth1 == 20  # alleen de wortelzetten
    assert agent.nodes > nodes_depth1


def test_depth_option_definition():
    agent = make_agent(3)
    d = agent.option_definitions["Depth"]
    assert d["type"] == "spin"
    assert d["min"] <= d["default"] <= d["max"]
    assert d["default"] == agent.depth == 3


# --- Transposition table ---

def test_transposition_table_reuses_exact_result():
    agent = make_agent(3)
    board = chess.Board()

    agent.minimax(board, 3, -INF, INF)
    assert agent.transposition_table

    nodes_before = agent.nodes
    agent.tt_hits = 0
    agent.minimax(board, 3, -INF, INF)

    assert agent.tt_hits == 1
    assert agent.nodes == nodes_before + 1


@pytest.mark.parametrize(
    ("alpha", "beta", "expected_bound"),
    [
        (-INF, -1, TT_LOWER),
        (1, INF, TT_UPPER),
        (-1, 1, TT_EXACT),
    ],
)
def test_quiescence_transposition_stores_correct_bound(alpha, beta, expected_bound):
    agent = ChessAgent(MaterialUtility(), 5.0, use_quiescence=True)
    board = chess.Board()

    agent.minimax(board, 0, alpha, beta)

    entry = agent.transposition_table[agent._tt_key(board)]
    assert entry.bound == expected_bound

    if expected_bound != TT_EXACT:
        assert agent.minimax(board, 0, -INF, INF) == 0


def test_transposition_table_reuses_best_move_for_ordering():
    agent = make_agent(2)
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")
    key = agent._tt_key(board)
    agent.transposition_table[key] = TTEntry(2, 0.0, TT_EXACT, move)
    ordered = agent._ordered_moves(board, move)

    assert ordered[0] == move


def test_calculate_move_clears_old_transposition_entries():
    agent = make_agent(2)
    board = chess.Board()
    agent.transposition_table[(123, False)] = TTEntry(1, 0.0, TT_EXACT, None)

    agent.calculate_move(board)

    assert (123, False) not in agent.transposition_table


def test_calculate_action_claims_threefold_when_losing():
    board = chess.Board("4k1n1/8/8/8/8/8/8/R3K1N1 b - - 0 1")
    for move in ["g8f6", "g1f3", "f6g8", "f3g1"] * 2:
        board.push_uci(move)
    agent = make_agent(depth=1)

    assert board.can_claim_threefold_repetition()
    assert agent.calculate_action(board) is None


def test_calculate_action_declines_threefold_when_ahead():
    board = chess.Board("4k1n1/8/8/8/8/8/8/3QK1N1 w - - 0 1")
    for move in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
        board.push_uci(move)
    agent = make_agent(depth=1)

    assert board.can_claim_threefold_repetition()
    assert agent.calculate_action(board) in board.legal_moves


def test_calculate_action_claims_fifty_move_draw_when_losing():
    board = chess.Board("4k3/8/8/8/8/8/P7/R3K3 b - - 99 50")
    agent = make_agent(depth=1)

    assert board.can_claim_fifty_moves()
    assert agent.calculate_action(board) is None


# --- Ticket 6: iteratieve verdieping met tijdslimiet ---

MIDDLE = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


def test_budget_from_movetime_and_cap():
    agent = make_agent()  # time_limit_move = 5.0
    board = chess.Board()
    assert agent._time_budget(board, {"movetime": 1000}) == pytest.approx(0.95)
    assert agent._time_budget(board, {"movetime": 60_000}) == 5.0  # maximum


def test_budget_from_clock_white_and_black():
    agent = make_agent()
    white = chess.Board()
    black = chess.Board()
    black.push_san("e4")
    clock = {"wtime": 60_000, "btime": 30_000, "winc": 1000}
    assert agent._time_budget(white, clock) == pytest.approx((60 / (cfg.TIME_GAME_MOVES - 1) + 0.8) * cfg.TIME_FACTOR_MG)  # zet 1
    assert agent._time_budget(black, clock) == pytest.approx(30 / (cfg.TIME_GAME_MOVES - 1) * cfg.TIME_FACTOR_MG)  # btime, binc 0


def test_budget_without_clock_and_with_almost_no_time():
    agent = make_agent()
    assert agent._time_budget(chess.Board(), {}) == 5.0
    assert agent._time_budget(chess.Board(), {"wtime": 100}) == pytest.approx(0.05)


def test_timed_search_respects_time_and_returns_legal_move():
    board = chess.Board(MIDDLE)
    fen = board.fen()
    agent = make_agent(8, seed=1, timed=True)
    start = time.perf_counter()
    move = agent.calculate_move(board, {"movetime": 300})
    elapsed = time.perf_counter() - start
    assert move in board.legal_moves
    assert board.fen() == fen
    assert elapsed < 1.0
    assert agent.last_depth >= 2


def test_timed_search_always_finishes_depth_one():
    agent = make_agent(8, seed=1, timed=True)
    board = chess.Board(MIDDLE)
    move = agent.calculate_move(board, {"movetime": 1})
    assert move in board.legal_moves
    assert agent.last_depth >= 1


def test_timeout_discards_unfinished_depth():
    agent = make_agent(8, seed=1, timed=True)
    board = chess.Board()
    # deadline al verstreken: diepte 1 komt klaar, daarna volgt een time-out
    move = agent._iterative_deepening(board.copy(stack=False), 4, budget=-1.0)
    assert move in board.legal_moves
    assert agent.last_depth < 4


def test_iterative_deepening_matches_fixed_depth_value():
    util = MaterialUtility()
    board = chess.Board(MIDDLE)
    best = max(
        (board.push(m), plain_minimax(board, 2, util), board.pop())[1]
        for m in list(board.legal_moves)
    )
    agent = make_agent(3, seed=3, timed=True)
    move = agent._iterative_deepening(board.copy(stack=False), 3, budget=None)
    board.push(move)
    assert plain_minimax(board, 2, util) == best
    assert agent.last_depth == 3


def test_timed_search_stops_early_on_mate():
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    agent = make_agent(8, seed=1, timed=True)
    assert agent.calculate_move(board, {"movetime": 2000}) == chess.Move.from_uci("a1a8")
    assert agent.last_depth == 1  # mat in 1 wordt al op diepte 1 gezien


def test_go_depth_in_timed_mode_is_fixed_depth():
    agent = make_agent(8, seed=1, timed=True)
    agent.calculate_move(chess.Board(), {"depth": 1})
    assert agent.nodes == 20
    assert agent.last_depth == 1


def test_uci_engine_script_plays_the_opening_profile():
    """De engine die En Croissant start, gebruikt de openingsprofielen en niet een willekeurige zet."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for _ in range(3):
        out = subprocess.run([sys.executable, "-m", "fiveaichess.engines.example_engine"], cwd=root, timeout=60,
                             input="uci\nposition startpos\ngo movetime 100\nquit\n", capture_output=True, text=True).stdout
        assert "bestmove c2c4" in out or "bestmove e2e4" in out or "bestmove d2d4" in out, out
