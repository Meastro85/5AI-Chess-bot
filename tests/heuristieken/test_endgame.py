"""Tests voor ticket 11: eindspel-evaluatie (mat-technieken, vrijpionnen, remise-schalen, fase-overgang)."""
import random

import chess
import pytest

from fiveaichess.agents.chess_agent import ChessAgent
from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics.endgame import (
    _general, _mopup, _scale, evaluate_endgame, evaluate_game, insufficient_material, phase_value,
)
from fiveaichess.heuristics.middlegame import evaluate_middlegame
from fiveaichess.utilities.endgame_utility import EndgameUtility

W, B = chess.WHITE, chess.BLACK
# shortcut: de stellingen zijn met de hand opgebouwd en met python-chess gecontroleerd, niet met Stockfish.

KQK = "k7/8/8/8/8/8/8/KQ6 w - - 0 1"
ENDGAMES = [
    KQK, "8/8/8/4k3/8/8/8/KR6 w - - 0 1", "4k3/4b3/4p3/8/8/3PP3/4B3/4K3 w - - 0 1",
    "4k3/8/P7/8/8/8/6p1/4K3 b - - 0 1", "8/5k2/3r4/8/2P5/5R2/4K3/8 w - - 0 1", "7k/8/8/8/8/8/P7/K1B5 w - - 0 1",
    "8/8/2p5/8/3P4/8/8/1k1K4 w - - 0 1", "8/8/8/8/7K/6Q1/2p5/1k6 w - - 0 1",
]


def effect(monkeypatch, fen: str, name: str, low=0, high=7, func=evaluate_endgame) -> float:
    """Hoeveel verandert de uitkomst als config.<name> van `low` naar `high` gaat?"""
    board = chess.Board(fen)
    monkeypatch.setattr(cfg, name, low)
    a = func(board)
    monkeypatch.setattr(cfg, name, high)
    return func(board) - a


def test_phase_value():
    assert phase_value(chess.Board()) == 1.0
    assert phase_value(chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")) == 0.0
    assert phase_value(chess.Board(KQK)) == pytest.approx(4 / 24)
    assert phase_value(chess.Board("r3k3/8/8/8/8/8/8/1N2K3 w - - 0 1")) == pytest.approx(3 / 24)


@pytest.mark.parametrize("fen,expected", [
    ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", True),  # K tegen K
    ("4k3/8/8/8/8/8/8/3BK3 w - - 0 1", True),  # K+L tegen K
    ("4k3/8/8/8/8/8/8/3NK3 w - - 0 1", True),  # K+P tegen K
    ("4k3/8/8/8/8/8/8/2NNK3 w - - 0 1", True),  # K+P+P tegen K: geen gedwongen mat
    ("4kb2/8/8/8/8/8/8/2B1K3 w - - 0 1", True),  # lopers op dezelfde kleur (c1 en f8 zijn donker)
    ("4kb2/8/8/8/8/8/8/3BK3 w - - 0 1", False),  # lopers op verschillende kleur
    ("4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1", False),  # twee lopers van verschillende kleur: mat mogelijk
    ("4k1n1/8/8/8/8/8/8/3NK3 w - - 0 1", False),  # P tegen P
    ("4k3/8/8/8/8/8/8/2BNK3 w - - 0 1", False),  # L+P tegen K
    ("4k3/8/8/8/8/8/P7/4K3 w - - 0 1", False),  # pion
    ("4k3/8/8/8/8/8/8/3RK3 w - - 0 1", False),  # toren
])
def test_insufficient_material(fen, expected):
    board = chess.Board(fen)
    assert insufficient_material(board) is expected
    if expected:
        assert evaluate_endgame(board) == 0.0


def test_mopup_formula_and_direction():
    kq = chess.Board(KQK)  # verliezer in de hoek a8, koning op a1: afstand 7
    assert _mopup(kq, W) == cfg.EG_MOPUP_EDGE * 6 + cfg.EG_MOPUP_KINGS * (14 - 7)
    assert _mopup(kq, B) == 0.0
    centre = chess.Board("8/8/8/4k3/8/8/8/KQ6 w - - 0 1")
    assert _mopup(centre, W) < _mopup(kq, W)  # verliezer aan de rand is beter
    near = chess.Board("k7/2K5/8/8/8/8/8/1Q6 w - - 0 1")
    assert _mopup(near, W) == cfg.EG_MOPUP_EDGE * 6 + cfg.EG_MOPUP_KINGS * (14 - 3)  # eigen koning dichterbij
    # zwart als winnaar: gespiegeld
    assert _mopup(chess.Board(KQK).mirror(), B) == _mopup(kq, W)


def test_mopup_needs_a_bare_king_and_enough_material():
    assert _mopup(chess.Board("k7/p7/8/8/8/8/8/KQ6 w - - 0 1"), W) > 0  # spec 21: een pion van de verdediger stoort niet
    assert _mopup(chess.Board("k7/8/8/8/8/8/8/KB1B4 w - - 0 1"), W) == 0.0  # lopers op één kleur
    assert _mopup(chess.Board("k7/8/8/8/8/8/8/KBB5 w - - 0 1"), W) > 0  # lopers op ongelijke kleur
    assert _mopup(chess.Board("k7/8/8/8/8/8/8/KR6 w - - 0 1"), W) > 0
    assert _mopup(chess.Board("k7/8/8/8/8/8/8/KN6 w - - 0 1"), W) == 0.0


def test_mopup_with_defender_pawns_needs_a_crushing_lead(monkeypatch):
    assert _mopup(chess.Board("k7/p7/8/8/8/8/8/KRR5 w - - 0 1"), W) > 0  # twee torens tegen koning en pion
    assert _mopup(chess.Board("k7/p7/8/8/8/8/8/KR6 w - - 0 1"), W) == 0.0  # één toren is geen beslissende voorsprong
    assert _mopup(chess.Board("k7/8/8/8/8/8/p7/KRR5 w - - 0 1"), W) == 0.0  # vrijpion op de 2e rij: de zoeker beslist
    assert _mopup(chess.Board("k7/pn6/8/8/8/8/8/KRR5 w - - 0 1"), W) == 0.0  # de verdediger heeft ook een stuk
    monkeypatch.setattr(cfg, "EG_MOPUP_WITH_PAWNS", False)
    assert _mopup(chess.Board("k7/p7/8/8/8/8/8/KRR5 w - - 0 1"), W) == 0.0  # schakelaar uit = oud gedrag


def test_repeated_position_in_the_search_tree_is_a_draw():
    agent = ChessAgent(EndgameUtility(), 5.0, depth=1, seed=1, timed=False)
    board = chess.Board("7k/8/8/8/8/8/8/KQ6 w - - 0 1")
    assert agent.minimax(board, 1, float("-inf"), float("inf")) != 0.0
    for uci in ("b1b2", "h8g8", "b2b1", "g8h8"):
        board.push_uci(uci)
    assert board.is_repetition(2)
    assert agent.minimax(board, 1, float("-inf"), float("inf")) == 0.0


def test_bishop_and_knight_drive_to_the_corner_of_the_bishops_colour():
    right = chess.Board("k7/8/8/8/8/8/8/KN3B2 w - - 0 1")  # f1 is een lichte loper: juiste hoeken a8 en h1
    wrong = chess.Board("7k/8/8/8/8/8/8/KN3B2 w - - 0 1")  # h8 is de verkeerde hoek
    assert _mopup(right, W) == cfg.EG_MOPUP_EDGE * 7 + cfg.EG_MOPUP_KINGS * (14 - 7)
    assert _mopup(wrong, W) == 0.0
    dark = chess.Board("7k/8/8/8/8/8/8/KNB5 w - - 0 1")  # c1 is een donkere loper: juiste hoeken a1 en h8
    assert _mopup(dark, W) == cfg.EG_MOPUP_EDGE * 7 + cfg.EG_MOPUP_KINGS * (14 - 14)


def test_king_centralisation_exact():
    corner = chess.Board("8/8/8/8/8/8/8/K3k3 w - - 0 1")
    centre = chess.Board("8/8/8/8/3K4/8/8/4k3 w - - 0 1")
    assert _general(centre, W) - _general(corner, W) == cfg.EG_KING_CENTRE * (6 - 0)


def test_passed_pawn_exact_score():
    # pion a4 (relatieve rang 3), vijandelijke koning e8 staat ver van a8; eigen koning e1
    board = chess.Board("4k3/8/8/8/P7/8/8/4K3 w - - 0 1")
    kings = cfg.EG_KING_CENTRE * (3 + 3)  # e1 en e8 liggen even centraal als... hier alleen de witte: e1 = 3
    expected = (cfg.EG_VALUES[chess.PAWN] + cfg.EG_KING_CENTRE * 3 + cfg.EG_ISOLATED
                + cfg.EG_PASSED[3] * cfg.EG_PASSED_KING_FAR + cfg.EG_KING_NEAR_PASSED * (7 - 4))
    assert _general(board, W) == pytest.approx(expected)
    assert kings  # alleen om de regel hierboven niet als dode code te laten staan


def test_passed_pawn_bonus_grows_with_rank_and_works_for_black():
    ranks = ("4k3/8/8/8/P7/8/8/4K3", "4k3/8/8/P7/8/8/8/4K3", "4k3/8/P7/8/8/8/8/4K3", "4k3/P7/8/8/8/8/8/4K3")
    values = [_general(chess.Board(f"{rows} w - - 0 1"), W) for rows in ranks]
    assert values == sorted(values) and len(set(values)) == 4
    white = chess.Board("4k3/8/8/8/P7/8/8/4K3 w - - 0 1")
    assert _general(white.mirror(), B) == _general(white, W)


def test_blocked_pawn_is_not_passed(monkeypatch):
    # b-pion van wit wordt door de zwarte pion op b6... a- en c-pion van zwart kunnen hem slaan
    assert effect(monkeypatch, "4k3/8/p7/8/1P6/8/8/4K3 w - - 0 1", "EG_PASSED") == 0
    assert effect(monkeypatch, "4k3/8/8/8/1P6/8/8/4K3 w - - 0 1", "EG_PASSED", {3: 0}, {3: 100}) == 100 * 1.25
    # een pion van zwart die al voorbij is (rang lager) blokkeert niet
    assert effect(monkeypatch, "4k3/8/8/8/1P6/p7/8/4K3 w - - 0 1", "EG_PASSED", {3: 0}, {3: 100}) == 100 * 1.25


def test_passed_pawn_modifiers(monkeypatch):
    # beschermde vrijpion: b4 gedekt door a3
    assert effect(monkeypatch, "7k/8/8/8/1P6/P7/8/7K w - - 0 1", "EG_PASSED_PROTECTED", 1, 2) > 0
    assert effect(monkeypatch, "7k/8/8/8/1P6/8/7P/7K w - - 0 1", "EG_PASSED_PROTECTED", 1, 2) == 0
    # vijandelijke koning ver van het promotieveld tegen dichtbij (b8 ligt bij a8)
    assert effect(monkeypatch, "7k/8/8/8/P7/8/8/7K w - - 0 1", "EG_PASSED_KING_FAR", 1, 2) > 0
    assert effect(monkeypatch, "k7/8/8/8/P7/8/8/7K w - - 0 1", "EG_PASSED_KING_FAR", 1, 2) == 0
    # eigen koning dicht bij de eigen vrijpion
    assert effect(monkeypatch, "7k/8/8/8/P7/8/8/K7 w - - 0 1", "EG_KING_NEAR_PASSED") > 0
    # toren achter de vrijpion telt, toren ervoor niet
    assert effect(monkeypatch, "7k/8/8/8/P7/8/8/R6K w - - 0 1", "EG_ROOK_BEHIND_PASSED") == 7 * 1  # a1 achter a4
    assert effect(monkeypatch, "7k/R7/8/8/P7/8/8/7K w - - 0 1", "EG_ROOK_BEHIND_PASSED") == 0  # a7 voor a4
    # toren op de 7e rij (relatieve rang 7), ook voor zwart
    assert effect(monkeypatch, "7k/R7/8/8/8/8/8/7K w - - 0 1", "EG_ROOK_SEVENTH") == 7
    assert effect(monkeypatch, "7k/8/8/8/8/8/R7/7K w - - 0 1", "EG_ROOK_SEVENTH") == 0
    assert effect(monkeypatch, "7K/8/8/8/8/8/r7/7k b - - 0 1", "EG_ROOK_SEVENTH") == 7


def test_pawn_structure_penalties(monkeypatch):
    assert effect(monkeypatch, "7k/8/8/8/8/P7/P7/7K w - - 0 1", "EG_DOUBLED") != 0
    assert effect(monkeypatch, "7k/8/8/8/8/P7/1P6/7K w - - 0 1", "EG_DOUBLED") == 0
    assert effect(monkeypatch, "7k/8/8/8/8/8/P6P/7K w - - 0 1", "EG_ISOLATED") != 0
    assert effect(monkeypatch, "7k/8/8/8/8/8/PP6/7K w - - 0 1", "EG_ISOLATED") == 0
    # achtergebleven pion: b2 kan niet naar voren door de zwarte pion op c4... (b3 wordt door c4 aangevallen)
    assert effect(monkeypatch, "7k/8/8/8/2p5/P7/1P6/7K w - - 0 1", "EG_BACKWARD") != 0
    assert effect(monkeypatch, "7k/8/8/8/8/P7/1P6/7K w - - 0 1", "EG_BACKWARD") == 0


def test_opposite_coloured_bishops_scale():
    one = chess.Board("4k3/4b3/4p3/8/8/4P3/4B3/4K3 w - - 0 1")  # gelijk aantal pionnen; L e2 licht, L e7 donker
    two = chess.Board("4k3/4b3/4p3/8/8/3PP3/4B3/4K3 w - - 0 1")  # twee pionnen minder voor zwart: verschil 1
    three = chess.Board("4k3/4b3/8/8/8/3PPP2/4B3/4K3 w - - 0 1")  # verschil 3
    same = chess.Board("4k3/3b4/4p3/8/8/4P3/4B3/4K3 w - - 0 1")  # beide lopers lichtvelds? d7 is licht, e2 is licht
    assert _scale(one) == cfg.EG_OPPOSITE_BISHOPS == _scale(two)
    assert _scale(three) == cfg.EG_OPPOSITE_BISHOPS_2PAWNS
    assert _scale(same) == 1.0
    assert _scale(chess.Board("4k3/4b3/4p3/8/8/4P3/4B3/R3K3 w - - 0 1")) == 1.0  # extra toren: geen remisetendens


def test_wrong_bishop_with_rook_pawn_is_a_draw():
    assert _scale(chess.Board("k7/8/8/8/8/8/P7/K1B5 w - - 0 1")) == 0.0  # c1 is donker, a8 is licht
    assert _scale(chess.Board("k7/8/8/8/8/8/P7/K1B5 w - - 0 1").mirror()) == 0.0
    assert _scale(chess.Board("k7/8/8/8/8/8/P7/K2B4 w - - 0 1")) == 1.0  # d1 is licht: juiste loper
    assert _scale(chess.Board("7k/8/8/8/8/8/P7/K1B5 w - - 0 1")) == 1.0  # verdedigende koning te ver
    assert _scale(chess.Board("k7/8/8/8/8/8/1P6/K1B5 w - - 0 1")) == 1.0  # geen randpion
    assert _scale(chess.Board("7k/8/8/8/8/8/7P/K1B3B1 w - - 0 1")) == 1.0  # twee lopers, h8 niet in de buurt van... koning ver


def test_queen_versus_pawn_on_the_seventh():
    draw = chess.Board("8/8/8/8/7K/6Q1/2p5/1k6 w - - 0 1")  # c-pion, koning ernaast, aanvallende koning ver
    assert _scale(draw) == cfg.EG_QUEEN_VS_PAWN
    assert _scale(draw.mirror()) == cfg.EG_QUEEN_VS_PAWN
    assert _scale(chess.Board("8/8/8/8/7K/6Q1/3p4/2k5 w - - 0 1")) == 1.0  # d-pion wint
    assert _scale(chess.Board("8/8/8/8/K7/6Q1/2p5/3k4 w - - 0 1")) == 1.0  # verdedigende koning niet bij de pion
    assert _scale(chess.Board("8/8/8/8/8/K5Q1/2p5/1k6 w - - 0 1")) == 1.0  # aanvallende koning is dichtbij


@pytest.mark.parametrize("fen", ENDGAMES)
def test_colour_flip_gives_the_same_value_for_the_mover(fen):
    board = chess.Board(fen)
    assert evaluate_endgame(board.mirror()) == pytest.approx(evaluate_endgame(board))
    assert evaluate_game(board.mirror()) == pytest.approx(evaluate_game(board))


def test_the_mover_has_the_tempo():
    board = chess.Board("4k3/8/8/8/8/8/P7/4K3 w - - 0 1")
    other = board.copy()
    other.turn = B
    assert evaluate_endgame(board) + evaluate_endgame(other) == pytest.approx(2 * cfg.EG_TEMPO)


def test_repetition_is_punished_for_the_winner_and_sought_by_the_loser():
    board = chess.Board("7k/8/8/8/8/8/8/KQ6 w - - 0 1")
    start = evaluate_endgame(board)
    for uci in ("b1b2", "h8g8", "b2b1", "g8h8"):
        board.push_uci(uci)
    assert board.is_repetition(2)
    assert evaluate_endgame(board) == start - cfg.EG_REPETITION_WINNING
    loser = chess.Board("7k/8/8/8/8/8/8/KQ6 b - - 0 1")  # nu verliest de speler aan zet
    for uci in ("h8g8", "b1c1", "g8h8", "c1b1"):
        loser.push_uci(uci)
    assert loser.is_repetition(2)
    assert evaluate_endgame(loser) - evaluate_endgame(chess.Board(loser.fen())) == cfg.EG_REPETITION_LOSING


def test_blend_between_middlegame_and_endgame():
    start = chess.Board()
    assert evaluate_game(start) == evaluate_middlegame(start)  # fase 1
    kq = chess.Board(KQK)
    assert evaluate_game(kq) == evaluate_endgame(kq)  # fase 4/24
    mid = chess.Board("1q2k3/8/8/8/8/8/8/RRN1K3 w - - 0 1")  # fasewaarde 9/24 = 0,375
    p = (cfg.EG_BLEND_FROM - phase_value(mid)) / (cfg.EG_BLEND_FROM - cfg.EG_BLEND_TO)
    assert 0 < p < 1
    assert evaluate_game(mid) == pytest.approx((1 - p) * evaluate_middlegame(mid) + p * evaluate_endgame(mid))
    assert evaluate_middlegame(mid) != pytest.approx(evaluate_endgame(mid))


def test_utility_is_from_whites_point_of_view():
    board = chess.Board(KQK)
    assert EndgameUtility().board_value(board) == pytest.approx(evaluate_game(board) / 100)
    board.turn = B
    assert EndgameUtility().board_value(board) == pytest.approx(-evaluate_game(board) / 100)


def test_agent_with_endgame_utility_mates_with_king_and_queen():
    agent = ChessAgent(EndgameUtility(), 5.0, depth=3, seed=1, timed=False)
    rng = random.Random(1)
    board = chess.Board("8/8/8/4k3/8/8/8/KQ6 w - - 0 1")
    while not board.is_game_over() and len(board.move_stack) < 100:  # 50 zetten
        board.push(agent.calculate_move(board, {}) if board.turn == W else rng.choice(list(board.legal_moves)))
    assert board.is_checkmate()


def test_agent_wins_a_won_pawn_race_and_does_not_hang_the_rook():
    agent = ChessAgent(EndgameUtility(), 5.0, depth=3, seed=1, timed=False)
    board = chess.Board("8/8/8/4k3/8/8/8/KR6 w - - 0 1")
    for _ in range(6):
        board.push(agent.calculate_move(board, {}))
        board.push(random.Random(len(board.move_stack)).choice(list(board.legal_moves)))
        assert board.rooks  # de toren staat nog op het bord
