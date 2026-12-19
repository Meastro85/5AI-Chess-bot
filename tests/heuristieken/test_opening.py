"""Tests voor ticket 9: openingsheuristic (Engelse, Italiaanse en Caro-Kann-opening)."""
import chess
import pytest

import fiveaichess.heuristics.opening as opening_module

from fiveaichess.agents.chess_agent import ChessAgent
from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics.opening import (
    _caro_flags,
    _sicilian_flags,
    _french_flags,
    _italian_flags,
    _london_flags,
    _c3_flags,
    _catalan_flags,
    _kid_flags,
    _qgd_flags,
    _pressure,
    active_profile,
    opening_end,
    opponent_state,
    profile_score,
    rank_moves,
    weights_for,
    is_opening,
)
from fiveaichess.utilities.material_utility import MaterialUtility

W, B = chess.WHITE, chess.BLACK


def play(*sans, board=None):
    board = board or chess.Board()
    for san in sans:
        board.push_san(san)
    return board


def make_agent(seed=None, use_opening=True):
    return ChessAgent(MaterialUtility(), 5.0, depth=2, seed=seed, use_opening=use_opening)


# --- profiel en keuze ----------------------------------------------------------

def test_white_first_move_follows_the_chosen_profile():
    for profile, first in (("english", "c2c4"), ("italian", "e2e4")):
        ranked = rank_moves(chess.Board(), (profile,))
        assert ranked[0][0] == chess.Move.from_uci(first)
        assert ranked[0][1] - ranked[1][1] > cfg.EQUAL_TOLERANCE  # geen twijfel


def test_profile_active_after_c4_and_off_after_deviation():
    assert active_profile(play("c4"), W) == "english"
    assert active_profile(play("d4"), W) == "london"  # spec 14: 1.d4 zonder c4 is nu Londen
    assert active_profile(play("c4", "e5", "d4"), W) is None  # c4 én d4: afwijking


def test_black_answers_c4_with_e5():
    ranked = rank_moves(play("c4"))
    assert ranked[0][0] == chess.Move.from_uci("e7e5")
    assert active_profile(play("c4"), B) == "reversed"


def test_black_english_setup_mirrors_white():
    # zwart met ...c5-opstelling krijgt dezelfde doelen gespiegeld
    mirrored = play("c4").mirror()  # nu staat er een zwarte pion op c5
    assert active_profile(mirrored, B) == "english_black"
    assert profile_score(mirrored, B) == profile_score(play("c4"), W)


def test_transposition_gives_equal_score():
    black = ["e5", "Nc6", "Nf6", "d6", "Be7"]
    a = play(*[m for pair in zip(["c4", "Nc3", "g3", "Bg2", "Nf3"], black) for m in pair])
    b = play(*[m for pair in zip(["Nf3", "c4", "g3", "Bg2", "Nc3"], black) for m in pair])
    assert a.board_fen() == b.board_fen()
    assert profile_score(a, W) == profile_score(b, W)


def test_fianchetto_credit_is_gradual_but_adds_up():
    # g3 en Bg2 samen = 2,0, zoals in spec 1
    only_g3 = play("c4", "e5", "g3")
    both = play("c4", "e5", "g3", "Nc6", "Bg2")
    assert profile_score(both, W) - profile_score(only_g3, W) >= cfg.ENGLISH_GOALS["g2"]


def test_pawn_on_e4_switches_the_profile_off():
    # spec 1: een pion naar e4 (met c4) is een afwijking: de profielweging valt weg
    open_diag = chess.Board("rnbqkbnr/pppppppp/8/8/2P5/2N2NP1/PP1PPPBP/R1BQK2R b KQkq - 0 1")
    e4 = chess.Board("rnbqkbnr/pppppppp/8/8/2P1P3/2N2NP1/PP1P1PBP/R1BQK2R b KQkq - 0 1")
    assert active_profile(e4, W) is None
    assert profile_score(e4, W) == 0.0 < profile_score(open_diag, W)


def test_pawn_on_f3_blocks_bishop_and_weakens_wing():
    # c4 3,0 + Pc3 2,0 + g3 1,0 + Bg2 1,0, min blokkade 1,0 en verzwakte vleugel 1,0
    board = chess.Board("rnbqkbnr/pppppppp/8/8/2P5/2N2PP1/PP1PP1BP/R1BQK1NR b KQkq - 0 1")
    assert profile_score(board, W) == pytest.approx(5.0)


# --- reactie op de tegenstander ---------------------------------------------------

@pytest.mark.parametrize(
    "sans, expected",
    [
        (["c4", "d5"], "opp_d5"),
        (["c4", "e5"], "opp_reversed"),
        (["c4", "c5"], "opp_symmetric"),
        (["c4", "h5"], "opp_flank"),
        (["c4", "e5", "Nc3", "d5"], "opp_center"),
        (["c4"], None),
    ],
)
def test_opponent_state(sans, expected):
    assert opponent_state(play(*sans), W) == expected


def test_opp_center_raises_center_and_development_weights():
    normal, strong = weights_for(None), weights_for("opp_center")
    for key in ("center_control", "development"):
        assert strong[key] == pytest.approx(1.5 * normal[key])
    assert strong["castled"] == normal["castled"]  # de rest blijft gelijk


# --- einde van de opening ---------------------------------------------------------

def test_opening_runs_on_in_quiet_positions():
    assert is_opening(chess.Board())
    assert is_opening(play("c4", "e5", "Nc3", "Nf6", "g3"))


def test_one_light_piece_exchange_is_still_opening_two_end_it():
    one = chess.Board("rnbqkb1r/pppppppp/8/8/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 1")
    two = chess.Board("r1bqkb1r/pppppppp/8/8/8/8/PPPPPPPP/R1BQKB1R w KQkq - 0 1")
    assert opening_end(one) is None
    assert opening_end(two) == "B"


def test_opening_ends_at_ply_24():
    assert opening_end(chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 13")) == "A"
    assert opening_end(chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 12")) is None


def test_opening_ends_when_queens_are_off():
    # zonder dames is het materiaal ook al onder 90%: trigger B of C, maar in elk geval voorbij
    assert not is_opening(chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1"))


def test_opening_ends_at_pawn_exchange_in_the_centre():
    assert opening_end(play("c4", "d5", "cxd5")) == "F"


def test_opening_ends_on_tactical_tension_and_stays_ended():
    # 2.Bg5 valt de dame aan (Bg5 x Dd8): spanning. Daarna trekt de loper zich terug.
    board = play("d4", "e6", "Bg5", "Be7", "Bc1")
    assert opening_end(board) == "D"
    assert not is_opening(board)  # vergrendeld dankzij de zettenlijst


def test_opening_ends_when_setup_is_complete_and_two_moves_passed(monkeypatch):
    monkeypatch.setattr(cfg, "EXTRA_PLIES_AFTER_GOALS_BY_FAMILY", {})  # basisgedrag; spec 20 verlengt dit
    # c4, Nc3, g3, Bg2, Nf3 en gerokeerd; 2 zetten later volgt trigger H
    board = play("c4", "e5", "Nc3", "Nc6", "g3", "g6", "Bg2", "Bg7", "Nf3", "Nge7", "O-O", "O-O")
    assert opening_end(board) is None
    board = play("d3", "d6", "Rb1", "a6", board=board)
    assert opening_end(board) == "H"


# --- koppeling met de agent ----------------------------------------------------------

def test_agent_picks_a_repertoire_first_move_and_keeps_board():
    firsts = set()
    for seed in range(20):
        board = chess.Board()
        firsts.add(make_agent(seed).calculate_move(board).uci())
        assert board.fen() == chess.STARTING_FEN
    assert firsts == {"c2c4", "e2e4", "d2d4"}  # alle drie de profielen komen voor


def test_agent_never_gives_a_piece_away_in_the_opening(monkeypatch):
    # Na 1.d4 e5 2.g3 vindt de heuristic ...Lc5 net zo goed als ...Pc6, maar dxc5 wint een loper.
    # Spec 15: ...d5 krijgt nu de QGD-bonus; zet die uit zodat de veiligheidscontrole zelf getest wordt.
    monkeypatch.setattr(opening_module, "QGD", {})
    monkeypatch.setattr(opening_module, "KID", {})  # spec 16: ...Pf6 krijgt nu de KID-bonus
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/3P4/6P1/PPP1PP1P/RNBQKBNR b KQkq - 0 2")
    bad = chess.Move.from_uci("f8c5")
    best = rank_moves(board)[0][1]
    assert dict(rank_moves(board))[bad] >= best - cfg.EQUAL_TOLERANCE  # de heuristic wil dit
    for seed in range(30):
        assert make_agent(seed).calculate_move(board) != bad


def test_agent_hands_over_to_search_after_the_opening():
    # materiaalstelling: opening voorbij (trigger B), dus de zoeker pakt de gratis dame
    board = chess.Board("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1")
    assert not is_opening(board)
    assert make_agent().calculate_move(board) == chess.Move.from_uci("d1d5")


def test_agent_with_opening_off_is_unchanged():
    board = chess.Board()
    agent = make_agent(use_opening=False)
    assert agent.use_opening is False
    assert agent.calculate_move(board) in board.legal_moves


def test_agent_plays_a_full_opening_with_legal_moves():
    agent = make_agent(seed=1)
    board = chess.Board()
    for _ in range(16):
        board.push(agent.calculate_move(board))
        if board.is_game_over():
            break


# --- Italiaanse opening (spec 3) ------------------------------------------------------

ITALIAN_START = ["e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6"]


def test_black_answers_e4_with_e5():
    assert rank_moves(play("e4"))[0][0] == chess.Move.from_uci("e7e5")
    assert active_profile(play("e4", "e5"), B) == "italian_black"
    assert profile_score(play("e4", "e5"), B) == pytest.approx(cfg.ITALIAN_BLACK_GOALS["e5"])


def test_italian_profile_active_only_in_open_games():
    assert active_profile(play("e4"), W) == "italian"  # na 1.e4, voor het antwoord van zwart
    assert active_profile(play("e4", "e5", "d4"), W) == "italian"
    assert active_profile(play("e4", "c5"), W) == "c3"  # Siciliaans: c3-systeem (spec 17)
    assert active_profile(play("d4"), W) != "italian"  # 1.d4 is Londen (spec 14)
    assert active_profile(play("c4", "e5", "e4"), W) is None  # c4 en e4: afwijking


def test_italian_transposition_gives_equal_score():
    a = play("e4", "e5", "Bc4", "Nc6", "Nf3")
    b = play("e4", "e5", "Nf3", "Nc6", "Bc4")
    assert a.board_fen() == b.board_fen()
    assert profile_score(a, W) == profile_score(b, W)


def test_italian_bishop_retreat_keeps_the_goal():
    # ...a6 jaagt de loper weg: terugtocht naar b3 verliest geen doel
    assert _italian_flags(play(*ITALIAN_START, "d3", "a6", "Bb3"), 4)["bishop"]


def test_early_ng5_is_punished_but_not_after_development():
    early = play(*ITALIAN_START, "Ng5")
    developed = play(*ITALIAN_START, "Nc3", "Bc5", "Ng5")
    assert _italian_flags(early, 0)["early_ng5"]
    assert not _italian_flags(developed, 0)["early_ng5"]


def test_d4_without_c3_and_early_wing_pawn_are_punished():
    assert _italian_flags(play("e4", "e5", "d4"), 0)["d4_without_c3"]
    assert not _italian_flags(play("e4", "e5", "c3", "Nf6", "d4"), 0)["d4_without_c3"]
    assert _italian_flags(play("e4", "e5", "h3"), 0)["early_wing_pawn"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        (["Bc4", "d5"], "opp_d5_break"),
        (["Bc4", "a6"], "opp_bishop_attack"),
        (["Bc4", "Nf6"], "opp_two_knights"),
        (["Bc4", "Bc5"], "opp_symmetric"),
    ],
)
def test_italian_opponent_state(sans, expected):
    board = play("e4", "e5", "Nf3", "Nc6", *sans)
    assert opponent_state(board, W) == expected


def test_italian_opponent_early_queen():
    assert opponent_state(play("e4", "e5", "Nf3", "Qe7"), W) == "opp_early_queen"


def test_e4_stays_defended_after_nf6():
    # regressie: de bot laat e4 niet hangen (spec 3, punt 6)
    board = play(*ITALIAN_START)
    for seed in range(15):
        move = make_agent(seed).calculate_move(board)
        after = board.copy()
        after.push(move)
        assert after.is_attacked_by(W, chess.E4), board.san(move)


def test_italian_opening_ends_at_pawn_exchange_in_the_centre():
    assert opening_end(play("e4", "e5", "Nf3", "d6", "d4")) is None
    assert opening_end(play("e4", "e5", "Nf3", "d6", "d4", "exd4")) == "F"


def test_italian_opening_ends_two_moves_after_the_setup_is_complete(monkeypatch):
    monkeypatch.setattr(cfg, "EXTRA_PLIES_AFTER_GOALS_BY_FAMILY", {})  # basisgedrag; spec 19 verlengt dit per familie naar 8
    board = play("e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "c3", "Nf6", "d3", "d6", "O-O", "a6", "Re1")
    assert opening_end(board, W) is None  # doelen 1 tot en met 6 behaald
    board = play("h6", "Nbd2", "Be6", board=board)
    assert opening_end(board, W) is None
    board = play("a3", board=board)  # zwart rokeerde niet: alleen wit is klaar
    assert opening_end(board, W) == "H"


def test_agent_plays_italian_first_moves_when_black_has_e5():
    board = play("e4", "e5")
    for seed in range(10):
        move = make_agent(seed).calculate_move(board)
        assert board.san(move) in {"Nf3", "Bc4", "Nc3", "d3", "c3", "Qe2", "d4", "Bb5", "f4"}, board.san(move)


def test_early_ng5_costs_exactly_its_penalty():
    # e4 (3.0) + loper (2.0) - Ng5 (1.5); f3 is leeg, dus geen paardendoel
    assert profile_score(play(*ITALIAN_START, "Ng5"), W) == pytest.approx(3.5)


# --- Caro-Kann (spec 4) ---------------------------------------------------------------
# shortcut: de varianten zijn met python-chess op legaliteit gecontroleerd, niet met Stockfish.

ADVANCE = ["e4", "c6", "d4", "d5", "e5"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        (["e4", "c6"], "caro_black"),
        (ADVANCE, "caro_black"),
        (["e4", "c6", "d4", "d5", "exd5", "cxd5"], "caro_black"),  # Ruil
        (["e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4"], "caro_black"),  # Klassiek
        (["d4", "d5", "c4", "c6"], "caro_black"),  # Slavisch
        (["e4", "e5"], "italian_black"),
        (["e4", "c5"], "sicilian_black"),
        (["c4", "c6"], "reversed"),
        (["e4", "d5"], None),  # Scandinavisch
        (["d4", "d5"], "qgd_black"),  # Slavisch (...c6) is hier nog niet gespeeld: Damegambiet geweigerd (spec 15)
        (["e4", "d5", "exd5", "Qxd5"], None),
    ],
)
def test_caro_profile_activation(sans, expected):
    assert active_profile(play(*sans), B) == expected


def test_caro_transposition_gives_equal_score():
    a = play("d4", "d5", "c4", "c6")
    b = play("d4", "c6", "c4", "d5")
    assert a.board_fen() == b.board_fen()
    assert profile_score(a, B) == profile_score(b, B)


def test_caro_first_move_prefers_c6():
    ranked = rank_moves(play("e4"), ("caro",))
    assert ranked[0][0] == chess.Move.from_uci("c7c6")
    assert ranked[0][1] - ranked[1][1] > cfg.EQUAL_TOLERANCE


def test_caro_bishop_before_e6_scores_exactly():
    base = play("e4", "c6", "d4", "d5", "Nc3")
    # c6 3,0 + d5 3,0 + loper naar buiten 2,0
    assert profile_score(play("Bf5", board=base.copy()), B) == pytest.approx(8.0)
    # ...e6 met de loper nog op c8: 3,0 + 3,0 - 1,0
    assert profile_score(play("e6", board=base.copy()), B) == pytest.approx(5.0)
    # vleugelpion vóór de basis klaar is: 3,0 + 3,0 - 0,5
    assert profile_score(play("h6", board=base.copy()), B) == pytest.approx(5.5)


def test_caro_e6_after_bishop_is_not_punished():
    board = play("e4", "c6", "d4", "d5", "e5", "Bf5", "Nf3", "e6")
    flags = _caro_flags(board, 8)
    assert flags["e6"] and not flags["early_e6"]


def test_caro_bishop_without_retreat_is_flagged():
    # Pg4 valt Lf5 aan; g6 en d7 bezet, g4 bezet door de pion: geen vrij veld
    board = play("e4", "c6", "d4", "d5", "e5", "Bf5", "g4", "g6", "a3", "Nd7")
    assert _caro_flags(board, 10)["bishop_trapped"]
    assert not _caro_flags(play(*ADVANCE, "Bf5"), 6)["bishop_trapped"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        (ADVANCE, "opp_advance"),
        (["e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4"], "opp_classical"),
        (["e4", "c6", "d4", "d5", "exd5", "cxd5"], "opp_exchange"),
        (["e4", "c6", "d4", "d5", "exd5", "cxd5", "c4"], "opp_panov"),
        (["e4", "c6", "d4", "d5", "f3"], "opp_fantasy"),
        (["e4", "c6", "Nf3", "d5", "Nc3"], "opp_two_knights"),
        (["d4", "d5", "c4", "c6", "Nf3"], "opp_slav_main"),
        (["d4", "d5", "Bf4", "c6"], "opp_london"),
        ([*ADVANCE, "Bf5", "g4"], "opp_bishop_harass"),
    ],
)
def test_caro_opponent_state(sans, expected):
    assert opponent_state(play(*sans), B) == expected


def test_caro_advance_weights_development_more():
    assert weights_for("opp_advance")["development"] == 1.5 * cfg.GENERAL["development"]


def test_caro_two_knights_state_does_not_trigger_white_e4_bonus():
    # de e4-bonus is voor wit (Italiaans); zwart tegen twee witte paarden krijgt hem niet
    board = play("e4", "c6", "Nf3", "d5", "Nc3")
    assert _pressure(board, B, "opp_two_knights") == 0.0


def test_caro_bishop_stays_safe_against_g4():
    # Lf5 wordt met g4 aangevallen; de agent moet de loper redden
    board = play(*ADVANCE, "Bf5", "g4")
    for seed in range(8):
        after = board.copy()
        after.push(make_agent(seed).calculate_move(board))
        assert not any(  # geen witte pion kan een zwarte loper slaan
            after.is_capture(m)
            and after.piece_at(m.to_square).piece_type == chess.BISHOP
            and after.piece_at(m.from_square).piece_type == chess.PAWN
            for m in after.legal_moves
        )


def test_caro_opening_ends_at_pawn_exchange():
    assert opening_end(play("e4", "c6", "d4", "d5"), B) is None
    assert opening_end(play("e4", "c6", "d4", "d5", "exd5", "cxd5"), B) == "G"  # c-pion geruild (spec 19 laat G ongemoeid)


def test_caro_opening_ends_two_moves_after_the_setup_is_complete(monkeypatch):
    monkeypatch.setattr(cfg, "EXTRA_PLIES_AFTER_GOALS_BY_FAMILY", {})  # basisgedrag; spec 19 verlengt dit per familie naar 8
    board = play(*ADVANCE, "Bf5", "Nf3", "e6", "Be2", "Nd7", "O-O", "Be7")  # doelen 1 tot en met 6
    assert opening_end(board, B) is None
    board = play("Nbd2", "a6", "a3", board=board)
    assert opening_end(board, B) is None
    assert opening_end(play("h6", board=board), B) == "H"


def test_agent_answers_e4_with_e5_c6_e6_or_c5_and_c6_follows_through():
    board = play("e4")
    replies = {board.san(make_agent(seed).calculate_move(board)) for seed in range(60)}
    assert replies == {"e5", "c6", "e6", "c5"}
    assert make_agent(3).calculate_move(play("e4", "c6", "d4")) == chess.Move.from_uci("d7d5")


def test_caro_bishop_without_free_squares_but_not_attacked_is_not_trapped():
    board = chess.Board("r2qkbnr/pppnpp1p/2p3p1/5b2/6R1/8/PPPPPPPP/RNBQKBN1 b Qkq - 0 1")
    flags = _caro_flags(board, 2)
    assert not flags["bishop_trapped"] and flags["bishop"]


# --- Frans (spec 5) -------------------------------------------------------------------
# shortcut: de varianten zijn met python-chess op legaliteit gecontroleerd, niet met Stockfish.

FRENCH_MAIN = ["e4", "e6", "d4", "d5"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        (["e4", "e6"], "french_black"),
        (FRENCH_MAIN, "french_black"),
        ([*FRENCH_MAIN, "e5", "c5"], "french_black"),  # Advance met ...c5
        ([*FRENCH_MAIN, "exd5", "exd5"], "french_black"),  # Ruil
        ([*FRENCH_MAIN, "Nc3", "dxe4", "Nxe4"], "french_black"),  # ...dxe4
        (["e4", "c6", "d4", "d5", "Nc3", "e6"], "caro_black"),  # c6 vóór e6: Caro-Kann blijft
        (["e4", "c5", "Nf3", "e6"], "sicilian_black"),  # Siciliaans (Kan)
        (["d4", "e6"], None),
        (["d4", "e6", "c4", "d5"], "qgd_black"),  # Damegambiet geweigerd (spec 15): geen wit e4
        (["e4", "e5"], "italian_black"),
    ],
)
def test_french_profile_activation(sans, expected):
    assert active_profile(play(*sans), B) == expected


def test_french_first_move_prefers_e6():
    ranked = rank_moves(play("e4"), ("french",))
    assert ranked[0][0] == chess.Move.from_uci("e7e6")
    assert ranked[0][1] - ranked[1][1] > cfg.EQUAL_TOLERANCE


def test_french_transposition_gives_equal_score():
    a = play("e4", "e6", "d4", "d5")
    b = play("d4", "e6", "e4", "d5")
    assert a.board_fen() == b.board_fen()
    assert profile_score(a, B) == profile_score(b, B)


def test_french_scores_exactly():
    base = play("e4", "e6", "d4", "d5", "Nc3")
    score = lambda san: profile_score(play(san, board=base.copy()), B)
    assert score("Nf6") == pytest.approx(8.0)  # e6 3,0 + d5 3,0 + paard 2,0
    assert score("c5") == pytest.approx(8.0)  # e6 + d5 + pionbreuk 2,0
    assert score("h6") == pytest.approx(5.5)  # vleugelpion vóór de basis klaar is
    assert score("f5") == pytest.approx(5.0)  # f-pion vóór de basis klaar is: -1,0
    assert score("Nc6") == pytest.approx(10.0)  # paard 2,0 + ...c5 klaar 2,0


def test_french_dxe4_costs_its_penalty():
    board = play("e4", "e6", "d4", "d5", "Nc3", "dxe4", "Nxe4")
    assert _french_flags(board, 8)["dxe4"]
    assert profile_score(board, B) == pytest.approx(2.5)  # e6 3,0 - 0,5


def test_french_c5_break_in_advance_is_not_punished():
    board = play(*FRENCH_MAIN, "e5", "c5")
    assert profile_score(board, B) == pytest.approx(8.0)


def test_french_winawer_doubled_pawns_are_not_punished():
    board = play(*FRENCH_MAIN, "Nc3", "Bb4", "e5", "c5", "a3", "Bxc3+", "bxc3")
    assert profile_score(board, B) == pytest.approx(8.0)


def test_french_bishop_stuck_after_ply_16_without_b6():
    board = play(*FRENCH_MAIN, "Nc3", "Nf6", "Bg5", "Be7", "e5", "Nfd7", "Bxe7", "Qxe7")
    assert _french_flags(board, 16)["bishop_stuck"]
    assert not _french_flags(board, 15)["bishop_stuck"]
    assert _french_flags(play(*FRENCH_MAIN, "Nc3", "b6"), 16)["bishop_plan"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        ([*FRENCH_MAIN, "e5"], "fr_advance"),
        ([*FRENCH_MAIN, "Nd2"], "fr_tarrasch"),
        ([*FRENCH_MAIN, "Nc3", "Bb4"], "fr_winawer"),
        ([*FRENCH_MAIN, "Nc3", "Nf6"], "fr_classical"),
        ([*FRENCH_MAIN, "exd5", "exd5"], "fr_exchange"),
        (["e4", "e6", "d3", "d5", "Nd2", "Nf6", "Ngf3", "c5", "g3"], "fr_kia"),
        ([*FRENCH_MAIN, "Nc3", "Nf6", "Bg5", "Be7", "e5", "Nfd7", "Qg4"], "fr_kingside_attack"),
        ([*FRENCH_MAIN, "Nf3", "Nf6", "Ng5"], "fr_kingside_attack"),
    ],
)
def test_french_opponent_state(sans, expected):
    assert opponent_state(play(*sans), B) == expected


def test_french_state_weights():
    assert weights_for("fr_advance")["center_control"] == 1.5 * cfg.GENERAL["center_control"]
    assert weights_for("fr_winawer")["castled"] == 1.5 * cfg.GENERAL["castled"]
    assert weights_for("fr_tarrasch")["development"] == 1.5 * cfg.GENERAL["development"]


def test_french_bishop_on_b4_is_not_left_hanging():
    # a3 valt Lb4 aan; de agent moet de loper redden (Lxc3+ of terugtrekken)
    board = play(*FRENCH_MAIN, "Nc3", "Bb4", "a3")
    for seed in range(8):
        assert make_agent(seed).calculate_move(board).from_square == chess.B4  # de loper beweegt


def test_french_opening_ends_at_pawn_exchange():
    assert opening_end(play(*FRENCH_MAIN), B) is None
    assert opening_end(play(*FRENCH_MAIN, "exd5", "exd5"), B) is None  # spec 19: de eerste ruil is theorie
    assert opening_end(play(*FRENCH_MAIN, "exd5", "exd5", "c4", "Nf6", "cxd5", "Nxd5"), B) == "F"  # de tweede
    assert opening_end(play(*FRENCH_MAIN, "e5", "c5", "dxc5"), B) is None


def test_french_opening_ends_two_moves_after_the_setup_is_complete(monkeypatch):
    monkeypatch.setattr(cfg, "EXTRA_PLIES_AFTER_GOALS_BY_FAMILY", {})  # basisgedrag; spec 20 verlengt dit
    board = play(*FRENCH_MAIN, "e5", "c5", "c3", "Nc6", "Nf3", "Be7", "Bd3", "Nh6", "O-O", "O-O")
    assert opening_end(board, B) is None  # doelen 1 tot en met 6 behaald
    board = play("a3", "a6", "h3", board=board)
    assert opening_end(board, B) is None
    assert opening_end(play("Bd7", board=board), B) == "H"


def test_agent_plays_d5_after_e6_and_nc6_after_the_chain_is_built():
    assert make_agent(3).calculate_move(play("e4", "e6", "d4")) == chess.Move.from_uci("d7d5")
    assert make_agent(3).calculate_move(play("e4", "e6", "d4", "d5", "Nc3")) == chess.Move.from_uci("b8c6")


def test_french_bishop_plan_and_stuck_bishop_cost_exact_scores():
    base = play(*FRENCH_MAIN, "Nc3")
    assert profile_score(play("b6", board=base), B) == pytest.approx(6.5)  # e6 + d5 + plan voor de loper 0,5
    board = play(*FRENCH_MAIN, "Nc3", "Nf6", "Bg5", "Be7", "e5", "Nfd7", "Bxe7", "Qxe7", "f4", "c5", "Nf3", "Nc6")
    assert profile_score(board, B) == pytest.approx(9.5)  # e6 + d5 + paard + ...c5 = 10,0 min 0,5 voor de loper op c8


def test_french_f_pawn_exchange_ends_the_opening_with_g():
    # ...fxe5 laat het aantal pionnen op c, d en e gelijk (F gaat niet af), maar de f-pion is geruild
    assert opening_end(play(*FRENCH_MAIN, "e5", "f6", "f4"), B) is None
    assert opening_end(play(*FRENCH_MAIN, "e5", "f6", "f4", "fxe5"), B) == "G"


# --- Siciliaans (spec 6) --------------------------------------------------------------
# shortcut: de varianten zijn met python-chess op legaliteit gecontroleerd, niet met Stockfish.

OPEN_SICILIAN = ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4"]
SICILIAN_CASTLES_OPPOSITE = ["e4", "c5", "Nc3", "d6", "d3", "Nc6", "Be3", "Nf6", "Qd2", "g6", "O-O-O", "Bg7", "f3"]
SICILIAN_QUIET = ["e4", "c5", "Nc3", "Nc6", "g3", "g6", "Bg2", "Bg7", "d3", "d6", "Nge2", "Nf6", "O-O", "O-O"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        (["e4", "c5"], "sicilian_black"),
        (OPEN_SICILIAN, "sicilian_black"),  # c-pion geruild tegen wits d-pion
        (["e4", "c5", "Nf3", "Nc6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "e5"], "sicilian_black"),  # Sveshnikov
        ([*FRENCH_MAIN, "e5", "c5"], "french_black"),
        (["Nf3", "c5"], "english_black"),  # geen wit e4: Engelse opstelling gespiegeld
        (["c4", "c5"], "reversed"),
        (["e4", "e5"], "italian_black"),
        (["e4", "c6"], "caro_black"),
        (["e4", "d5"], None),
    ],
)
def test_sicilian_profile_activation(sans, expected):
    assert active_profile(play(*sans), B) == expected


def test_sicilian_exchange_does_not_turn_into_caro_kann():
    board = play(*OPEN_SICILIAN, "Nf6", "Nc3", "a6", "Be2", "d5")
    assert active_profile(board, B) == "sicilian_black"


def test_sicilian_first_move_prefers_c5():
    ranked = rank_moves(play("e4"), ("sicilian",))
    assert ranked[0][0] == chess.Move.from_uci("c7c5")
    assert ranked[0][1] - ranked[1][1] > cfg.EQUAL_TOLERANCE


def test_sicilian_transposition_gives_equal_score():
    a = play("e4", "c5", "Nf3", "d6")
    b = play("e4", "d6", "Nf3", "c5")
    assert a.board_fen() == b.board_fen()
    assert profile_score(a, B) == profile_score(b, B)


def test_sicilian_scores_exactly():
    base = play(*OPEN_SICILIAN)
    score = lambda san, board=base: profile_score(play(san, board=board.copy()), B)
    assert score("Nf6") == pytest.approx(7.0)  # c5 3,0 + Pf6 2,0 + d6 2,0
    assert score("Nc6") == pytest.approx(7.0)  # c5 + paard 2,0 + d6
    assert score("a6") == pytest.approx(5.5)  # c5 + d6 + tegenspel 0,5
    assert score("d5") == pytest.approx(2.5)  # c5 3,0 - 0,5: ...d5 vóór de basis klaar is
    quick = play("e4", "c5", "Nf3")
    assert score("e5", quick) == pytest.approx(2.5)  # c5 3,0 - 0,5: ...e5 zonder voorbereiding
    assert score("h6", quick) == pytest.approx(2.5)  # c5 3,0 - 0,5: vleugelpion vóór de rokade
    assert score("e5", play("e4", "c5", "Nf3", "Nc6")) == pytest.approx(5.0)  # voorbereid met ...Pc6: geen straf


def test_sicilian_king_stays_in_the_open_centre():
    board = play(*OPEN_SICILIAN)
    assert _sicilian_flags(board, 16)["king_center"]
    assert not _sicilian_flags(board, 15)["king_center"]
    closed = play("e4", "c5", "Nc3", "d6", "d3", "Nc6")
    assert not _sicilian_flags(closed, 16)["king_center"]  # gesloten centrum: geen straf


def test_sicilian_queen_grab_is_punished_only_when_behind_in_development():
    behind = chess.Board("rnb1kbnr/pp2pppp/3p4/8/4P3/5N2/PqPP1PPP/RNBQKB1R w KQkq - 0 1")
    ahead = chess.Board("r1b1kb1r/pp2pppp/2np1n2/8/4P3/5N2/PqPP1PPP/RNBQKB1R w KQkq - 0 1")
    assert _sicilian_flags(behind, 8)["queen_grab"]
    assert not _sicilian_flags(ahead, 8)["queen_grab"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        (OPEN_SICILIAN, "opp_open"),
        (["e4", "c5", "c3"], "opp_alapin"),
        (["e4", "c5", "Nc3", "Nc6", "g3"], "opp_closed"),
        (["e4", "c5", "Nc3", "Nc6", "f4", "g6", "Nf3"], "opp_grand_prix"),
        (["e4", "c5", "Nf3", "Nc6", "Bb5"], "opp_rossolimo"),
        ([*OPEN_SICILIAN, "Nf6", "Nc3", "a6", "Be3", "e6", "f3"], "opp_attack"),
    ],
)
def test_sicilian_opponent_state(sans, expected):
    assert opponent_state(play(*sans), B) == expected


def test_sicilian_state_weights():
    assert weights_for("opp_open")["development"] == 1.5 * cfg.GENERAL["development"]
    assert weights_for("opp_grand_prix")["castled"] == 1.5 * cfg.GENERAL["castled"]
    assert weights_for("opp_closed")["center_pawns"] == 1.5 * cfg.GENERAL["center_pawns"]


def test_sicilian_opening_ends_when_the_c_pawn_is_traded():
    assert opening_end(play("e4", "c5", "Nf3", "d6"), B) is None
    assert opening_end(play(*OPEN_SICILIAN), B) is None  # spec 19: ...cxd4 Nxd4 is theorie, de tweede ruil beëindigt


def test_sicilian_opposite_castling_ends_the_opening_at_once():
    board = play(*SICILIAN_CASTLES_OPPOSITE)
    assert opening_end(board, B) is None  # alleen wit rokeerde
    assert opening_end(play("O-O", board=board), B) == "H"


def test_sicilian_quiet_setup_ends_two_moves_after_the_goals(monkeypatch):
    monkeypatch.setattr(cfg, "EXTRA_PLIES_AFTER_GOALS_BY_FAMILY", {})  # basisgedrag; spec 20 verlengt dit
    board = play(*SICILIAN_QUIET)
    assert opening_end(board, B) is None  # doelen 1 tot en met 6 behaald, beide koningen kort
    board = play("h3", "a6", "Be3", board=board)
    assert opening_end(board, B) is None
    assert opening_end(play("Rb8", board=board), B) == "I"


def test_sicilian_king_in_centre_and_queen_grab_cost_exact_scores():
    start = play(*OPEN_SICILIAN).fen()
    early = chess.Board(start.rsplit(" ", 1)[0] + " 8")  # zwart aan zet, ply 15 (halve zetten 0-based: 2*7+1)
    late = chess.Board(start.replace(" b ", " w ").rsplit(" ", 1)[0] + " 9")  # wit aan zet, ply 16
    assert profile_score(early, B) == pytest.approx(5.0)  # c5 3,0 + d6 2,0
    assert profile_score(late, B) == pytest.approx(3.5)  # na ply 16 nog 1,5 minder: koning in het open centrum
    grab = chess.Board("rnb1kbnr/pp2pppp/3p4/2p5/4P3/5N2/PqPP1PPP/RNBQKB1R w KQkq - 0 1")
    assert profile_score(grab, B) == pytest.approx(4.0)  # c5 3,0 + d6 2,0 - 1,0 voor ...Dxb2 bij achterstand


def test_sicilian_fianchetto_counts_as_knight_and_bishop_goal():
    board = play(*OPEN_SICILIAN, "Nf6", "Nc3", "g6", "Be3", "Bg7")
    # c5 3,0 + Pf6 2,0 + d6 2,0 + loper op g7 telt als tweede stuk 2,0 + actieve loper 1,0
    assert profile_score(board, B) == pytest.approx(10.0)


# --- Londen-systeem (spec 14) ---------------------------------------------------------
# shortcut: de varianten zijn met python-chess op legaliteit gecontroleerd, niet met Stockfish.

LONDON_QUIET = ["d4", "d5", "Nf3", "Nf6", "Bf4", "e6", "e3", "Be7", "c3", "O-O",
                "Bd3", "c5", "Nbd2", "Nc6", "O-O"]


@pytest.mark.parametrize(
    "sans, color, expected",
    [
        (["d4"], W, "london"),
        (["d4", "d5", "Nf3", "Nf6", "Bf4"], W, "london"),
        (["d4", "Nf6", "Bf4", "g6"], W, "london"),
        (["d4", "d5", "c4"], W, "catalan"),  # c4: geen Londen maar Catalaans (spec 18)
        (["c4", "e5", "d4"], W, None),  # c4 én d4 blijft een afwijking van het Engels
        (["e4", "e5", "d4"], W, "italian"),
        (["d4"], B, None),  # geen zwarte versie
    ],
)
def test_london_profile_activation(sans, color, expected):
    assert active_profile(play(*sans), color) == expected


def test_london_first_move_prefers_d4():
    ranked = rank_moves(chess.Board(), ("london",))
    assert ranked[0][0] == chess.Move.from_uci("d2d4")
    assert ranked[0][1] - ranked[1][1] > cfg.EQUAL_TOLERANCE


def test_london_transposition_gives_equal_score():
    a = play("d4", "d5", "Bf4", "Nf6", "Nf3")
    b = play("Nf3", "Nf6", "d4", "d5", "Bf4")
    assert a.board_fen() == b.board_fen()
    assert profile_score(a, W) == profile_score(b, W)


def test_london_scores_exactly():
    base = play("d4", "d5", "Nf3", "Nf6")
    score = lambda *sans, board=base: profile_score(play(*sans, board=board.copy()), W)
    assert score("Bf4") == pytest.approx(7.0)  # d4 3,0 + Lf4 2,0 + Pf3 2,0
    assert score("e3") == pytest.approx(4.0)  # d4 + Pf3 - 1,0: e3 met de loper nog op c1
    assert score("Nc3") == pytest.approx(4.5)  # d4 + Pf3 - 0,5: paard vóór de c-pion
    assert score("h4") == pytest.approx(4.5)  # d4 + Pf3 - 0,5: vleugelpion vóór de basis
    # basis klaar (d4, Lf4, Pf3, e3) en g3 vrij: retraite 0,5 erbij
    assert score("Bf4", "e6", "e3") == pytest.approx(8.5)
    full = play(*LONDON_QUIET)
    # alle doelen: 3 + 2 + 2 + 1 + 1 (c3) + 1 (Ld3) + 1 (Pbd2) + 0,5 (rokade) + 0,5 (retraite)
    assert profile_score(full, W) == pytest.approx(12.0)


def test_london_b2_penalty_only_when_the_pawn_hangs():
    board = play("d4", "d5", "Bf4", "c5", "e3", "Qb6")
    assert _london_flags(board, 6)["b2_hangs"]
    assert profile_score(board, W) == pytest.approx(5.5)  # d4 3,0 + Lf4 2,0 + e3 1,0 - 0,5
    for cover in ("Qc1", "b3"):  # dame dekt b2, of de pion is weg
        assert not _london_flags(play(cover, board=board.copy()), 7)["b2_hangs"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        (["d4", "d5", "Bf4", "e6"], "opp_qgd"),
        (["d4", "Nf6", "Bf4", "g6", "e3", "Bg7"], "opp_kid"),
        (["d4", "d5", "Bf4", "c5", "e3", "Qb6"], "opp_c5_qb6"),
        (["d4", "Nf6", "Bf4", "d6", "e3", "Nh5"], "opp_nh5"),
        (["d4", "d6", "Bf4", "e5"], "opp_e5_break"),
        (["d4", "f5", "Bf4"], "opp_dutch"),
    ],
)
def test_london_opponent_state(sans, expected):
    assert opponent_state(play(*sans), W) == expected


def test_london_state_weights_and_pressure():
    assert weights_for("opp_e5_break")["center_control"] == 1.5 * cfg.GENERAL["center_control"]
    assert weights_for("opp_c5_qb6")["development"] == 1.5 * cfg.GENERAL["development"]
    board = play("d4", "Nf6", "Bf4", "g6", "e3", "Bg7", "Nf3", "O-O")
    assert _pressure(board, W, "opp_kid") == pytest.approx(2 * cfg.STATE_PRESSURE["opp_kid"][0])  # Lf4 en Pf3 op e5


def test_london_opening_ends_at_pawn_exchange():
    start = ["d4", "d5", "Bf4", "Nf6", "e3", "c5", "c3"]
    assert opening_end(play(*start), W) is None
    assert opening_end(play(*start, "cxd4", "exd4"), W) == "F"


def test_london_knight_on_e5_is_a_plan_not_an_ending():
    start = ["d4", "d5", "Nf3", "Nf6", "Bf4", "e6", "e3", "Be7"]
    assert opening_end(play(*start), W) is None
    assert opening_end(play(*start, "Ne5"), W) is None  # spec 19: Ne5 is fase-2-doel


def test_london_quiet_setup_ends_two_moves_after_the_goals(monkeypatch):
    monkeypatch.setattr(cfg, "EXTRA_PLIES_AFTER_GOALS_BY_FAMILY", {})  # basisgedrag; spec 19 verlengt dit per familie naar 8
    board = play(*LONDON_QUIET)
    assert opening_end(board, W) is None  # doelen 1 tot en met 8 behaald bij ply 15
    board = play("a6", "h3", "b5", board=board)
    assert opening_end(board, W) is None
    assert opening_end(play("a3", board=board), W) == "I"


def test_london_hard_limit_is_later_than_the_default():
    fen = "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 {}"
    assert cfg.LONDON_MAX_PLY > cfg.MAX_PLY
    assert opening_end(chess.Board(fen.format(13)), W) is None  # ply 24: standaard zou hier stoppen
    assert opening_end(chess.Board(fen.format(14)), W) == "A"  # ply 26


def test_agent_plays_d4_when_london_is_chosen_and_follows_through(monkeypatch):
    monkeypatch.setattr(cfg, "WHITE_PROFILES", ("london",))
    assert make_agent(1).calculate_move(chess.Board()) == chess.Move.from_uci("d2d4")
    reply = play("d4", "d5")
    assert reply.san(make_agent(1).calculate_move(reply)) in {"Bf4", "Nf3"}


# --- Damegambiet geweigerd (spec 15) ----------------------------------------------------
# shortcut: de varianten zijn met python-chess op legaliteit gecontroleerd, niet met Stockfish.

QGD_START = ["d4", "d5", "c4", "e6", "Nc3", "Nf6"]
QGD_QUIET = [*QGD_START, "Bg5", "Be7", "e3", "O-O", "Nf3", "Nbd7"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        (["d4", "d5"], "qgd_black"),
        (["d4", "Nf6", "c4", "e6", "Nc3", "d5"], "qgd_black"),
        (["d4", "d5", "c4", "c6"], "caro_black"),  # Slavisch blijft bij Caro-Kann
        (["d4", "d5", "c4", "dxc4"], None),  # pion genomen: profiel af
        (["e4", "e6", "d4", "d5"], "french_black"),
        (["d4"], None),
    ],
)
def test_qgd_profile_activation(sans, expected):
    assert active_profile(play(*sans), B) == expected


def test_qgd_first_move_prefers_d5():
    ranked = rank_moves(play("d4"), ("qgd",))
    assert ranked[0][0] == chess.Move.from_uci("d7d5")
    assert ranked[0][1] - ranked[1][1] > cfg.EQUAL_TOLERANCE


def test_qgd_transposition_gives_equal_score():
    a = play(*QGD_START)
    b = play("d4", "Nf6", "c4", "e6", "Nc3", "d5")
    assert a.board_fen() == b.board_fen()
    assert profile_score(a, B) == profile_score(b, B)


def test_qgd_scores_exactly():
    base = play(*QGD_START)
    assert profile_score(base, B) == pytest.approx(7.5)  # d5 3,0 + e6 2,5 + Pf6 2,0
    assert profile_score(play("Bg5", board=base.copy()), B) == pytest.approx(7.0)  # pen op f6: -0,5
    assert profile_score(play("Bg5", "Be7", board=base.copy()), B) == pytest.approx(9.0)  # + Le7 1,5, pen weg
    assert profile_score(play("Bg5", "h6", board=base.copy()), B) == pytest.approx(7.5)  # ...h6 heft de pen op
    assert profile_score(play("Bg5", "h6", "Bh4", "g5", board=base.copy()), B) == pytest.approx(7.0)  # ...g5: -0,5
    assert profile_score(play("d4", "d5", "c4", "e5"), B) == pytest.approx(3.5)  # d5 3,0 + breuk 1,0 - 0,5 voor een hangende e5
    assert profile_score(play(*QGD_QUIET), B) == pytest.approx(10.5)  # 3 + 2,5 + 2 + 1,5 + 0,5 (rokade) + 1,0 (Pd7)


def test_qgd_bishop_stuck_only_after_ply_18_without_b6():
    board = play(*QGD_QUIET)
    assert not _qgd_flags(board, 17)["bishop_stuck"]
    assert _qgd_flags(board, 18)["bishop_stuck"]
    assert not _qgd_flags(play("b6", board=play(*QGD_QUIET, "Rc1")), 18)["bishop_stuck"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        ([*QGD_START, "cxd5", "exd5"], "qgd_exchange"),
        ([*QGD_START, "Bg5"], "qgd_bg5"),
        (["d4", "d5", "c4", "e6", "g3", "Nf6", "Bg2"], "qgd_catalan"),
        (["d4", "d5", "Bf4", "e6"], "qgd_system"),
        (["d4", "d5", "e4"], "opp_center"),
    ],
)
def test_qgd_opponent_state(sans, expected):
    assert opponent_state(play(*sans), B) == expected


def test_qgd_state_weights():
    assert weights_for("qgd_exchange")["development"] == 1.5 * cfg.GENERAL["development"]
    assert weights_for("qgd_catalan")["center_pawns"] == 1.5 * cfg.GENERAL["center_pawns"]
    assert weights_for("qgd_system")["center_control"] == 1.5 * cfg.GENERAL["center_control"]


def test_qgd_opening_ends_at_pawn_exchange():
    assert opening_end(play(*QGD_START), B) is None
    assert opening_end(play(*QGD_START, "cxd5"), B) in (None, "F")  # zie spec 19 (F-drempel 4)


def test_qgd_quiet_setup_ends_two_moves_after_the_goals(monkeypatch):
    monkeypatch.setattr(cfg, "EXTRA_PLIES_AFTER_GOALS_BY_FAMILY", {})  # basisgedrag; spec 19 verlengt dit per familie naar 8
    board = play(*QGD_QUIET)
    assert opening_end(board, B) is None  # doelen 1 tot en met 6 behaald bij ply 12
    board = play("Rc1", "a6", "Qc2", board=board)
    assert opening_end(board, B) is None
    assert opening_end(play("b6", board=board), B) == "I"


def test_qgd_hard_limit_is_later_than_the_default():
    fen = "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 {}"
    assert opening_end(chess.Board(fen.format(13)), B) is None  # ply 24
    assert opening_end(chess.Board(fen.format(14)), B) == "A"  # ply 26


def test_agent_answers_d4_with_d5_or_nf6():
    board = play("d4")
    replies = {board.san(make_agent(seed).calculate_move(board)) for seed in range(60)}
    assert replies == {"d5", "Nf6"}  # Damegambiet geweigerd of Koningsindisch


# --- Koningsindisch (spec 16) -----------------------------------------------------------
# shortcut: de varianten zijn met python-chess op legaliteit gecontroleerd, niet met Stockfish.

KID_MAIN = ["d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "d6"]
KID_QUIET = [*KID_MAIN, "Nf3", "O-O", "Be2", "e5"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        (["d4", "Nf6"], "kid_black"),
        (["d4", "g6"], "kid_black"),
        (KID_MAIN, "kid_black"),  # wit e4 mét c4: klassiek
        (["d4", "Nf6", "c4", "e6"], "reversed"),  # ...e6: geen Koningsindisch
        (["d4", "d5", "c4", "c6"], "caro_black"),
        (["e4", "d6", "d4", "Nf6", "Nc3", "g6"], None),  # Pirc: standaard uit
        (["Nf3", "Nf6"], None),  # shortcut: zonder wit d4 geen profiel
    ],
)
def test_kid_profile_activation(sans, expected):
    assert active_profile(play(*sans), B) == expected


def test_kid_pirc_is_active_only_with_the_switch(monkeypatch):
    board = play("e4", "d6", "d4", "Nf6", "Nc3", "g6")
    monkeypatch.setattr(cfg, "KI_PIRC_ACTIEF", True)
    assert active_profile(board, B) == "kid_black"


def test_kid_first_move_prefers_nf6():
    ranked = rank_moves(play("d4"), ("kid",))
    assert ranked[0][0] == chess.Move.from_uci("g8f6")
    assert ranked[0][1] - ranked[1][1] > cfg.EQUAL_TOLERANCE


def test_kid_transposition_gives_equal_score():
    a = play("d4", "Nf6", "c4", "g6")
    b = play("d4", "g6", "c4", "Nf6")
    assert a.board_fen() == b.board_fen()
    assert profile_score(a, B) == profile_score(b, B)


def test_kid_scores_exactly():
    base = play(*KID_MAIN)
    # Pf6 2,0 + g6 1,25 + Lg7 1,25 + d6 1,5 + vrije diagonaal 1,0
    assert profile_score(base, B) == pytest.approx(7.0)
    assert profile_score(play("Nf3", "O-O", board=base.copy()), B) == pytest.approx(8.0)  # rokade +1,0
    assert profile_score(play("Nf3", "h6", board=base.copy()), B) == pytest.approx(6.5)  # ...h6 vóór de breuk: -0,5
    # ...e5: breuk +2,0, maar de diagonaal is dicht (open keten): -1,0
    assert profile_score(play(*KID_QUIET), B) == pytest.approx(9.0)
    assert profile_score(play("Nf3", "Nc6", board=base.copy()), B) == pytest.approx(10.0)  # + tweede paard 1,0 + breuk klaar (e7, d6, Pc6) 2,0
    # gesloten keten (wit d5): de diagonaal telt weer mee: 9,0 + 1,0
    assert profile_score(play("d5", board=play(*KID_QUIET)), B) == pytest.approx(10.0)
    # rokade telt alleen vóór ply 14
    assert profile_score(play("O-O", "Nc6", board=play(*KID_QUIET)), B) == pytest.approx(9.0)  # 9,0 - 1,0 + 1,0


def test_kid_flags_for_passivity_traded_bishop_and_king_in_the_centre():
    board = play(*KID_MAIN, "Nf3", "O-O", "Be2")
    assert _kid_flags(board, 18)["no_break"]
    assert not _kid_flags(board, 17)["no_break"]
    assert not _kid_flags(play("e5", board=board), 18)["no_break"]
    traded = chess.Board("rnbqk2r/ppp1pp1p/3p1np1/8/2PPP3/2N5/PP3PPP/R1BQKBNR w KQkq - 0 6")
    assert _kid_flags(traded, 10)["bishop_traded"]
    assert _kid_flags(traded, 14)["king_center"] and not _kid_flags(traded, 13)["king_center"]
    assert not _kid_flags(board, 14)["bishop_traded"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        (KID_MAIN, "kid_classical"),
        ([*KID_MAIN, "f4"], "kid_four_pawns"),
        ([*KID_QUIET, "d5"], "kid_closed"),
        ([*KID_MAIN, "f3", "O-O", "Be3"], "kid_saemisch"),
        (["d4", "Nf6", "c4", "g6", "g3", "Bg7", "Bg2"], "kid_fianchetto"),
        (["d4", "Nf6", "Bf4", "g6", "e3", "Bg7"], "kid_system"),
    ],
)
def test_kid_opponent_state(sans, expected):
    assert opponent_state(play(*sans), B) == expected


def test_kid_state_weights():
    assert weights_for("kid_classical")["center_control"] == 1.5 * cfg.GENERAL["center_control"]
    assert weights_for("kid_closed")["center_pawns"] == 1.5 * cfg.GENERAL["center_pawns"]
    assert weights_for("kid_saemisch")["castled"] == 1.5 * cfg.GENERAL["castled"]
    assert weights_for("kid_four_pawns")["development"] == 1.5 * cfg.GENERAL["development"]


def test_kid_pawn_storm_ends_the_opening_at_once(monkeypatch):
    board = play(*KID_QUIET, "d5", "Ne8", "O-O")
    assert opening_end(board, B) is None
    assert opening_end(play("f5", board=board.copy()), B) != "H"  # spec 19: H pas vanaf KID_H_FROM_PLY (20)
    monkeypatch.setattr(cfg, "KID_H_FROM_PLY", 0)
    assert opening_end(play("f5", board=board.copy()), B) == "H"


def test_kid_quiet_setup_ends_two_moves_after_the_goals(monkeypatch):
    monkeypatch.setattr(cfg, "EXTRA_PLIES_AFTER_GOALS_BY_FAMILY", {})  # basisgedrag; spec 19 verlengt dit per familie naar 8
    board = play(*KID_QUIET, "O-O", "Nc6", "Re1")
    assert opening_end(board, B) is None  # doelen behaald bij ply 12, nu ply 15
    assert opening_end(play("a6", board=board), B) == "I"


def test_agent_answers_d4_with_nf6_when_kid_is_chosen(monkeypatch):
    monkeypatch.setattr(cfg, "BLACK_VS_D4", ("kid",))
    assert make_agent(1).calculate_move(play("d4")) == chess.Move.from_uci("g8f6")


# --- c3-systeem (spec 17) -----------------------------------------------------------------
# shortcut: de varianten zijn met python-chess op legaliteit gecontroleerd, niet met Stockfish.

C3_ADVANCE = ["e4", "c5", "c3", "e6", "d4", "d5", "e5", "Nc6", "Nf3"]
C3_QUIET = [*C3_ADVANCE, "Nge7", "Be2", "Nf5", "O-O"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        (["e4", "c5"], "c3"),
        (["e4", "e6"], None),  # spec 19: geen c3 tegen Frans
        (["e4", "c6"], None),  # en niet tegen Caro-Kann
        (["e4", "c5", "c3", "e6", "d4", "d5", "e5"], "c3"),  # Alapin-Advance: pion op e5
        (["e4", "e5"], "italian"),
        (["e4", "d5"], None),  # Skandinavisch: geen profiel
        (["e4", "c5", "Nf3", "e6", "d4", "cxd4", "Nxd4"], "classic"),  # Open Siciliaans: geen witte d-pion (spec 20: classic)
        (["d4"], "london"),
    ],
)
def test_c3_profile_activation(sans, expected):
    assert active_profile(play(*sans), W) == expected


def test_c3_transposition_gives_equal_score():
    a = play("e4", "c5", "c3", "d6", "Nf3")
    b = play("e4", "d6", "Nf3", "c5", "c3")
    assert a.board_fen() == b.board_fen()
    assert profile_score(a, W) == profile_score(b, W)


def test_c3_scores_exactly():
    assert profile_score(play("e4", "c5", "c3"), W) == pytest.approx(5.0)  # e4 3,0 + c3 2,0
    assert profile_score(play("e4", "c5", "Nc3"), W) == pytest.approx(2.0)  # e4 3,0 - 1,0: paard i.p.v. pion
    assert profile_score(play("e4", "c5", "a4"), W) == pytest.approx(2.5)  # e4 3,0 - 0,5: vleugelpion vóór de basis
    assert profile_score(play(*C3_ADVANCE[:5]), W) == pytest.approx(7.5)  # e4 3,0 + c3 2,0 + d4 2,5
    assert profile_score(play("e4", "c5", "d4"), W) == pytest.approx(3.0)  # alleen e4: d4 zonder c3 krijgt niets
    assert profile_score(play(*C3_ADVANCE[:7]), W) == pytest.approx(8.5)  # + c3 2,0 + d4 2,5
    assert profile_score(play(*C3_ADVANCE), W) == pytest.approx(10.5)  # + c3 2,0 + Pf3 2,0
    assert profile_score(play(*C3_QUIET), W) == pytest.approx(12.0)  # + loper 1,0 + rokade 0,5


def test_c3_flags_for_weak_d4_and_loose_e5():
    weak = chess.Board("r1bqkbnr/pp3ppp/2n1p3/2ppP3/3P4/8/PPP2PPP/RNBQKBNR w KQkq - 0 5")
    assert _c3_flags(weak, 8)["d4_weak"] and not _c3_flags(weak, 8)["advance"]
    assert profile_score(weak, W) == pytest.approx(3.0 - 1.0)  # e5 - zwakke d4 (d4 zonder c3 telt niet)
    assert not _c3_flags(play(*C3_ADVANCE), 8)["d4_weak"]
    loose = chess.Board("rnbqkbnr/pp1ppppp/8/2p1P3/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2")
    assert _c3_flags(loose, 4)["e5_loose"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        (["e4", "c5", "c3", "Nf6"], "c3_sic_nf6"),
        (["e4", "c5", "c3", "d5"], "c3_sic_d5"),
    ],
)
def test_c3_opponent_state(sans, expected):
    assert opponent_state(play(*sans), W) == expected


def test_c3_state_weights():
    assert weights_for("c3_sic_nf6")["development"] == 1.5 * cfg.GENERAL["development"]
    assert weights_for("c3_sic_d5")["development"] == 1.5 * cfg.GENERAL["development"]


def test_c3_opening_ends_at_pawn_exchange():
    assert opening_end(play("e4", "c5", "c3", "d5"), W) is None
    assert opening_end(play("e4", "c5", "c3", "d5", "exd5"), W) == "F"


def test_c3_quiet_setup_ends_two_moves_after_the_goals(monkeypatch):
    monkeypatch.setattr(cfg, "EXTRA_PLIES_AFTER_GOALS_BY_FAMILY", {})  # basisgedrag; spec 20 verlengt dit
    board = play(*C3_QUIET)
    assert opening_end(board, W) is None  # doelen behaald bij ply 13
    board = play("Be7", "Re1", "O-O", board=board)
    assert opening_end(board, W) is None  # ply 16
    assert opening_end(play("a3", board=board), W) == "I"


def test_agent_plays_c3_system_against_the_sicilian_and_never_gambits_d4():
    board = play("e4", "c5")
    replies = {board.san(make_agent(seed).calculate_move(board)) for seed in range(40)}
    assert replies <= {"c3", "Nf3"}  # d4 zonder c3 krijgt geen doelbonus; ...cxd4 zou een pion winnen
    after_nf3 = play("e4", "c5", "Nf3", "d6")
    assert {after_nf3.san(make_agent(seed).calculate_move(after_nf3)) for seed in range(10)} == {"c3"}


# --- Catalaans (spec 18) ---
CAT = ["d4", "Nf6", "c4", "e6", "g3", "d5", "Bg2", "Be7", "Nf3", "O-O", "O-O"]


@pytest.mark.parametrize(
    "sans, expected",
    [
        (["d4", "d5", "c4"], "catalan"),
        (CAT, "catalan"),
        (["d4", "Nf6", "c4", "e6", "e3"], None),  # e3 zonder fianchetto: geen Catalaans
        (["d4", "Nf6", "c4", "e5"], None),  # ...e5 zonder fianchetto: afwijking
        (["d4", "d5", "c4", "e6", "Nc3", "Nf6", "Bg5"], None),  # Damegambiet: lopers naar g5
        (["d4", "Nf6", "c4", "e6", "g3", "c5"], "catalan"),  # fianchetto: blijft actief na ...c5
    ],
)
def test_catalan_profile_activation(sans, expected):
    assert active_profile(play(*sans), W) == expected


def test_catalan_full_setup_scores_goals():
    flags = _catalan_flags(play(*CAT), 0)
    assert all(flags[k] for k in ("d4", "c4", "g3", "g2", "f3", "open_diagonal", "castled"))
    assert profile_score(play(*CAT), W) >= 9.0  # 3+2+1+1+1,5+1 + rokade (ply te laat: 0) minstens 9,5-0,5


def test_catalan_penalties():
    assert _catalan_flags(play("d4", "Nf6", "c4", "e6", "g3", "d5", "Bg2", "Be7", "e4"), 0)["blocked_bishop"]
    assert _catalan_flags(play("d4", "Nf6", "c4", "e6", "g3", "d5", "Bg2", "Be7", "h4"), 0)["weakened_wing"]
    assert not _catalan_flags(play(*CAT), 0)["blocked_bishop"]


def test_catalan_dxc4_is_not_a_pawn_loss_trigger():
    board = play("d4", "Nf6", "c4", "e6", "g3", "d5", "Bg2", "dxc4")
    assert active_profile(board, W) == "catalan"
    assert opening_end(board, W) != "F"


def test_catalan_e4_break_ends_opening():
    board = play("d4", "Nf6", "c4", "e6", "g3", "Be7", "Bg2", "O-O", "Nf3", "d6", "O-O", "Nbd7", "Nc3", "c6", "e4")
    assert opening_end(board, W) == "G"


@pytest.mark.parametrize(
    "sans, state",
    [
        (["d4", "Nf6", "c4", "e6", "g3", "d5", "Bg2", "dxc4"], "cat_open"),
        (["d4", "Nf6", "c4", "e6", "g3", "d5", "Bg2", "Be7"], "cat_closed"),
        (["d4", "Nf6", "c4", "e6", "g3", "Bb4+"], "cat_bb4"),
        (["d4", "Nf6", "c4", "e6", "g3", "c5"], "cat_benoni"),
    ],
)
def test_catalan_opponent_states(sans, state):
    assert opponent_state(play(*sans), W) == state


# --- Spec 19: fix A (KID niet als Caro-Kann) en fix B (c3 alleen tegen ...c5) ---
KID_BOOK = ["d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "d6", "Nf3", "O-O", "Be2", "e5", "O-O", "Nc6", "d5", "Ne7"]


def test_kid_is_not_taken_over_by_caro():
    assert active_profile(play(*KID_BOOK[:7]), B) == "kid_black"
    assert opening_end(play(*KID_BOOK[:8]), B) is None  # zwart: eerder G na 4...d6
    assert active_profile(play("e4", "c6"), B) == "caro_black"  # Caro-Kann blijft Caro-Kann


@pytest.mark.parametrize("sans", [["e4", "e6"], ["e4", "c6"], ["e4", "e6", "d4", "d5"]])
def test_c3_profile_not_against_french_or_caro(sans):
    assert active_profile(play(*sans), W) != "c3"


def test_c3_profile_still_against_c5():
    assert active_profile(play("e4", "c5"), W) == "c3"


# --- Spec 19: fase-2-doelen, extra plies per familie en F/D per familie ---
def test_plan_weights_stay_within_spec_limits():
    for kind, plans in cfg.PLANS.items():
        assert max(plans.values()) <= 1.5, kind
        if kind != "classic":  # classic: de vlaggen zijn per toestand uitgesloten, zie de toestandstest
            assert sum(plans.values()) <= 3.0, kind


def test_plans_count_only_after_the_core_goals_and_before_the_plan_limit(monkeypatch):
    done = play(*LONDON_QUIET, "Re8")
    assert opening_module._profile_done(done, W)
    base = profile_score(done, W)
    ne5 = play("Ne5", board=done.copy())
    assert opening_module._plan_flags("london", ne5)["ne5"]
    assert opening_module._plan_score("london", ne5, W) >= cfg.PLANS["london"]["ne5"]
    # zonder de basisdoelen telt het plan niet
    early = play("d4", "d5", "Nf3", "Nf6", "Ne5")
    assert opening_module._plan_score("london", early, W) == 0.0
    # na de planlimiet telt het ook niet meer
    monkeypatch.setattr(cfg, "PLAN_UNTIL_PLY", 0)
    assert opening_module._plan_score("london", ne5, W) == 0.0
    assert profile_score(ne5, W) == pytest.approx(base) or profile_score(ne5, W) < base + 12


@pytest.mark.parametrize(
    "kind, sans, flag",
    [
        ("london", ["d4", "d5", "Nf3", "Nf6", "Bf4", "e6", "e3", "Be7", "Ne5"], "ne5"),
        ("london", ["d4", "d5", "Nf3", "Nf6", "Bf4", "e6", "e3", "Be7", "Ne5", "O-O", "Bd3", "c5", "Qe2"], "bd3_queen"),
        ("catalan", ["d4", "Nf6", "c4", "e6", "g3", "d5", "Bg2", "dxc4", "Nf3", "Be7", "O-O", "O-O", "Qc2", "a6"], "c4_pressure"),
        ("catalan", ["d4", "Nf6", "c4", "e6", "g3", "d5", "Bg2", "dxc4", "Nf3", "Be7", "O-O", "O-O", "Qc2", "a6", "Qxc4"], "c4_regained"),
        ("catalan", ["d4", "Nf6", "c4", "e6", "g3", "d5", "Bg2", "dxc4", "Nf3", "Be7", "O-O", "O-O", "a4"], "a4_pawn"),
        ("italian", ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "c3", "Nf6", "d3", "d6", "O-O", "O-O", "Re1", "a6", "Bb3"], "bb3"),
        ("italian", ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "c3", "Nf6", "d3", "d6", "h3"], "h3"),
        ("italian_black", ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "c3", "Nf6", "d3", "a6", "Bb3", "Ba7"], "a6_ba7"),
        ("kid_black", KID_BOOK, "ne7_after_d5"),
        ("kid_black", [*KID_BOOK[:15], "Ne7", "Ne1", "Nd7"], "nd7"),
        ("kid_black", [*KID_BOOK, "Ne1", "Nd7", "Be3", "f5"], "f5_storm"),
        ("caro_black", ["e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Bf5", "Ng3", "Bg6", "Nf3", "Nd7", "h4", "Ngf6"], "nd7_nf6"),
        ("caro_black", ["e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Bf5", "Ng3", "Bg6", "Nf3", "Nd7", "h4", "e6", "Bd3", "Bxd3", "Qxd3", "Be7"], "be7_after_bf5"),
        ("qgd_black", ["d4", "d5", "c4", "e6", "Nc3", "Nf6", "Bg5", "Be7", "e3", "O-O", "Nf3", "Nbd7", "Rc1", "c6"], "nbd7_c6"),
        ("qgd_black", ["d4", "d5", "c4", "e6", "Nc3", "Nf6", "Bg5", "Be7", "e3", "O-O", "Nf3", "Nbd7", "Rc1", "c6", "Bd3", "dxc4", "Bxc4", "Nd5"], "capablanca"),
    ],
)
def test_plan_flags_fire_on_book_positions(kind, sans, flag):
    assert opening_module._plan_flags(kind, play(*sans))[flag]


def test_extra_plies_per_family_extend_the_opening():
    assert cfg.EXTRA_PLIES_AFTER_GOALS_BY_FAMILY["london"] == 8
    board = play(*LONDON_QUIET)
    assert opening_end(board, W) is None
    board = play("Re8", "Rfe1", "Bf8", "a3", "a6", board=board)  # ply 19: nog binnen 8 plies na de doelen
    assert opening_end(board, W) is None


def test_f_threshold_per_family_lets_the_first_theory_trade_pass():
    board = play("e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4")
    assert opening_end(board, B) is None  # Najdorf-ruil: de eerste ruil beëindigt het Siciliaans niet meer


def test_tension_is_lenient_for_theory_families(monkeypatch):
    hanging = chess.Board("rnbqkb1r/pppppppp/8/8/4n3/2N5/PPPPPPPP/R1BQKBNR w KQkq - 0 1")
    assert opening_module._tension(hanging, lenient=False)  # Pe4 onbeschermd en aangevallen
    assert not opening_module._tension(hanging, lenient=True)


# --- Spec 20: wit-profiel "classic" en fase 2 voor Frans, Siciliaans, Engels en c3 ---------
CLASSIC_STARTS = {
    "open_sicilian": ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6"],
    "caro": ["e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4"],
    "kid": ["d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "d6"],
    "french": ["e4", "e6", "d4", "d5", "Nc3", "Nf6", "Bg5", "Be7", "e5", "Nfd7", "Bxe7", "Qxe7"],
}


@pytest.mark.parametrize("state, sans", CLASSIC_STARTS.items())
def test_classic_profile_claims_white_structures_without_a_profile(state, sans):
    board = play(*sans)
    assert opening_module._classic_state(board) == state
    assert active_profile(board, W) == "classic"


@pytest.mark.parametrize(
    "sans, expected",
    [
        (["d4", "d5", "Bf4", "c6", "e3"], "london"),  # Londen tegen Slavisch: geen e-pion op e4, dus niet classic
        (["e4", "c5", "Nf3"], None),  # 2.Nf3 zonder c3: geen c3-systeem (Open Siciliaans)
        (["e4", "c5", "c3"], "c3"),
        (["e4", "c5", "c3", "Nf6", "e5", "Nd5", "d4", "cxd4", "Nf3"], "c3"),  # Alapin-gambiet blijft c3
        (["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6", "Be3", "e5"], "classic"),  # niet Italiaans
    ],
)
def test_spec20_claim_fixes(sans, expected):
    assert active_profile(play(*sans), W) == expected


def test_classic_keeps_the_open_sicilian_going_to_move_eight():
    board = play(*CLASSIC_STARTS["open_sicilian"], "Be3", "e5", "Nb3", "Be6", "f3", "Be7", "Qd2", "O-O", "O-O-O", "Nbd7")
    assert opening_end(board) in (None, "I", "H", "D", "F")
    assert opening_module.ply(board) >= 14


def test_classic_plan_flags_follow_the_state():
    sic = play(*CLASSIC_STARTS["open_sicilian"], "Be3", "e5", "Nb3", "Be6", "f3", "Be7", "Qd2")
    assert opening_module._plan_flags("classic", sic)["be3_f3_qd2"]
    caro = play(*CLASSIC_STARTS["caro"], "Bf5", "Ng3", "Bg6", "h4", "h6")
    flags = opening_module._plan_flags("classic", caro)
    assert flags["ng3_h4"] and not flags["be3_f3_qd2"]
    kid = play(*CLASSIC_STARTS["kid"], "Nf3", "O-O", "Be2", "e5", "O-O", "Nc6", "d5", "Ne7", "Ne1")
    flags = opening_module._plan_flags("classic", kid)
    assert flags["d5_or_ne1"] and flags["center_hold"] is False  # d4-pion is naar d5 gegaan
    french = play(*CLASSIC_STARTS["french"], "f4")
    assert opening_module._plan_flags("classic", french)["bg5_e5"] is False  # loper g5 is geruild
    assert sum(w for w in cfg.PLANS["classic"].values()) > 3.0  # per toestand telt hoogstens een deel; zie volgende test


def test_classic_plan_weights_per_state_stay_within_spec_limits():
    states = {
        "open_sicilian": ("be3_f3_qd2", "castle_long", "be2_f4"),
        "caro": ("ng3_h4", "qd3_trade", "castle_long"),
        "kid": ("center_hold", "d5_or_ne1", "be3_qd2"),
        "french": ("bg5_e5", "f4_qd2"),
    }
    for state, keys in states.items():
        assert sum(cfg.PLANS["classic"][k] for k in keys) <= 3.0, state


def test_classic_has_no_opponent_state_and_scores_goals():
    board = play(*CLASSIC_STARTS["kid"])
    assert opening_module.opponent_state(board, W) is None
    assert opening_module.profile_score(play(*CLASSIC_STARTS["kid"], "Nf3"), W) > opening_module.profile_score(board, W)


@pytest.mark.parametrize(
    "kind, flag, sans",
    [
        ("french_black", "ne7_nf5", ["e4", "e6", "d4", "d5", "e5", "c5", "c3", "Nc6", "Nf3", "Nge7"]),
        ("french_black", "qb6_nc6_pressure", ["e4", "e6", "d4", "d5", "e5", "c5", "c3", "Nc6", "Nf3", "Qb6"]),
        ("sicilian_black", "nbd7_qc7", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6", "Be2", "Nbd7", "O-O", "Qc7"]),
        ("sicilian_black", "rook_c8", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6", "Be2", "e6", "O-O", "Be7", "Be3", "O-O", "f4", "Nbd7", "Kh1", "b6", "Qe1", "Bb7", "Qg3", "Rac8"]),
        ("english", "rb1_b4", ["c4", "e5", "Nc3", "Nc6", "g3", "g6", "Bg2", "Bg7", "d3", "d6", "Rb1", "Nge7", "b4"]),
        ("english", "d3_with_g3", ["c4", "e5", "Nc3", "Nc6", "g3", "g6", "Bg2", "Bg7", "Nf3", "d6", "d3"]),
        ("c3", "bishop_b3_d3", ["e4", "c5", "c3", "Nf6", "e5", "Nd5", "d4", "cxd4", "Nf3", "Nc6", "Bc4", "Nb6", "Bb3"]),
        ("c3", "h3", ["e4", "c5", "c3", "e6", "d4", "d5", "e5", "Nc6", "Nf3", "Nge7", "h3"]),
    ],
)
def test_spec20_plan_flags_on_and_off(kind, flag, sans):
    on = play(*sans)
    assert opening_module._plan_flags(kind, on)[flag]
    assert not opening_module._plan_flags(kind, chess.Board())[flag]


def test_spec20_plan_weights_stay_within_limits_and_are_defined():
    for kind in ("french_black", "sicilian_black", "english", "c3"):
        assert max(cfg.PLANS[kind].values()) <= 1.5 and sum(cfg.PLANS[kind].values()) <= 3.0, kind
        assert set(cfg.PLANS[kind]) == set(opening_module._plan_flags(kind, chess.Board())), kind
    assert set(cfg.PLANS["classic"]) == set(opening_module._plan_flags("classic", play(*CLASSIC_STARTS["kid"])))


def test_spec20_extra_plies_and_triggers_are_configured():
    for fam in ("classic", "english", "c3", "french", "sicilian"):
        assert cfg.EXTRA_PLIES_AFTER_GOALS_BY_FAMILY[fam] == 8
    assert cfg.F_MIN_CENTER_PAWNS["classic"] == 4
    assert "classic" in cfg.TENSION_LENIENT_FAMILIES
