"""Tests voor ticket 10: middenspel-evaluatie (materiaal, koningsveiligheid, mobiliteit, pionstructuur)."""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import chess
import pytest

from fiveaichess.agents.chess_agent import ChessAgent
from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics.middlegame import cheap_features, evaluate_middlegame, features
from fiveaichess.utilities.material_utility import MaterialUtility
from fiveaichess.utilities.middlegame_utility import MiddlegameUtility

W, B = chess.WHITE, chess.BLACK
ROOT = Path(__file__).resolve().parents[1]
# shortcut: de stellingen zijn met de hand opgebouwd en met python-chess gecontroleerd, niet met Stockfish.


def feat(fen: str, color: bool = W) -> dict[str, float]:
    return features(chess.Board(fen), color)


def random_positions(count=12, plies=20, seed=3):
    rng = random.Random(seed)
    for _ in range(count):
        board = chess.Board()
        for _ in range(plies):
            moves = list(board.legal_moves)
            if not moves or board.is_game_over():
                break
            board.push(rng.choice(moves))
        yield board


def test_every_feature_has_a_weight():
    assert set(features(chess.Board(), W)) == set(cfg.MG_WEIGHTS)


def test_start_position_is_only_the_tempo():
    assert evaluate_middlegame(chess.Board()) == pytest.approx(cfg.MG_TEMPO)


@pytest.mark.parametrize("board", list(random_positions()))
def test_mirrored_position_has_the_same_value(board):
    assert evaluate_middlegame(board) == pytest.approx(evaluate_middlegame(board.mirror()))


def test_queen_up_is_worth_much_more_than_pawn_up():
    queen = evaluate_middlegame(chess.Board("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1"))
    pawn = evaluate_middlegame(chess.Board("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"))
    assert queen > 5 * (pawn - cfg.MG_TEMPO)


def test_bishop_pair_counts():
    assert feat("4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1")["bishop_pair"] == 1
    assert feat("4k3/8/8/8/8/8/8/2B1KN2 w - - 0 1")["bishop_pair"] == 0


def test_king_shield_and_open_file():
    full = feat("6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1")
    gap = feat("6k1/5ppp/8/8/8/8/5PP1/6K1 w - - 0 1")
    assert (full["shield"], full["shield_missing"], full["king_open_file"]) == (3, 0, 0)
    assert (gap["shield"], gap["shield_missing"], gap["king_open_file"]) == (2, 1, 1)
    # dezelfde stelling met dames en torens: de koning zonder h-pion staat slechter
    assert evaluate_middlegame(chess.Board("r2q2k1/5ppp/8/8/8/8/5PP1/R2Q2K1 w - - 0 1")) < evaluate_middlegame(
        chess.Board("r2q2k1/5ppp/8/8/8/8/5PPP/R2Q2K1 w - - 0 1")
    )


def test_king_attackers_need_two_pieces_and_defenders_count():
    two = feat("6k1/5ppp/8/8/7q/5n2/5PPP/6K1 w - - 0 1")
    one = feat("6k1/5ppp/8/8/7q/8/5PPP/6K1 w - - 0 1")
    assert two["king_attack"] == 120  # paard 2 + dame 5 = 7, tabelwaarde voor 6 of meer
    assert one["king_attack"] == 0  # één aanvaller: geen aanval
    assert feat("6k1/5ppp/8/8/8/5N2/5PPP/6K1 w - - 0 1")["king_defenders"] == 1


def test_king_in_the_centre_without_castling_and_open_file():
    assert feat("r3k2r/pppp1ppp/8/8/8/8/PPPP1PPP/R3K2R w - - 0 1")["king_center"] == 1
    assert feat("r3k2r/pppp1ppp/8/8/8/8/PPPP1PPP/R3K2R w KQkq - 0 1")["king_center"] == 0  # rokade nog mogelijk
    assert feat("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w - - 0 1")["king_center"] == 0  # geen open d- of e-lijn


def test_king_safety_fades_when_pieces_leave_the_board():
    board = chess.Board("4r1k1/5ppp/8/8/8/8/5PP1/4R1K1 w - - 0 1")  # niet-pionmateriaal 1000 -> schaal 0,25
    expected = sum(
        cfg.MG_WEIGHTS[k] * v * (0.25 if k in cfg.MG_KING_KEYS else 1.0)
        for k, v in cheap_features(board, W).items()
    ) - sum(
        cfg.MG_WEIGHTS[k] * v * (0.25 if k in cfg.MG_KING_KEYS else 1.0)
        for k, v in cheap_features(board, B).items()
    ) + cfg.MG_TEMPO
    assert evaluate_middlegame(board) == pytest.approx(expected)


def test_knight_mobility_and_edge_penalty():
    corner = feat("4k3/8/8/8/8/8/8/N3K3 w - - 0 1")
    centre = feat("4k3/8/8/8/3N4/8/8/4K3 w - - 0 1")
    assert corner["mob_knight"] == 2 - 4 and corner["bad_knight"] == 1
    assert centre["mob_knight"] == 8 - 4 and centre["bad_knight"] == 0
    assert centre["pst"] > corner["pst"]


def test_enemy_pawn_attacks_reduce_safe_mobility():
    free = feat("4k3/8/8/8/3N4/8/8/4K3 w - - 0 1")["mob_knight"]
    hit = feat("4k3/3p4/8/8/3N4/8/8/4K3 w - - 0 1")["mob_knight"]  # de pion op d7 dekt c6 en e6
    assert (free, hit) == (4, 2)


def test_bad_rook_and_bad_bishop():
    assert feat("4k3/8/8/8/8/8/P7/R3K3 w - - 0 1")["bad_rook"] == 1
    assert feat("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")["bad_rook"] == 0  # open lijn
    assert feat("4k3/8/8/8/8/8/PPPP4/2B1K3 w - - 0 1")["bad_bishop"] == 1


def test_doubled_and_isolated_pawns():
    f = feat("4k3/8/8/8/8/P7/P7/4K3 w - - 0 1")
    assert f["doubled"] == 1 and f["isolated_queenside"] == 2 and f["isolated"] == 0
    assert feat("4k3/8/8/8/8/8/7P/4K3 w - - 0 1")["isolated"] == 1  # koningsvleugel: zwaarder gewicht


def test_backward_pawn():
    f = feat("4k3/8/8/4p3/2P5/3P4/8/4K3 w - - 0 1")
    assert f["backward"] == 1 and f["isolated"] == 0 and f["isolated_queenside"] == 0


def test_passed_pawn_grows_with_rank_and_protection():
    r4 = feat("4k3/8/8/8/3P4/8/8/4K3 w - - 0 1")["passed"]
    r6 = feat("4k3/8/3P4/8/8/8/8/4K3 w - - 0 1")["passed"]
    assert (r4, r6) == (20, 60)
    assert feat("4k3/8/3P4/2P5/8/8/8/4K3 w - - 0 1")["passed"] == 60 * 1.5 + 35  # d6 beschermd door c5
    assert feat("4k3/3p4/3P4/8/8/8/8/4K3 w - - 0 1")["passed"] == 0  # geblokkeerd door een zwarte pion
    assert feat("4k3/8/8/8/3P4/8/8/4K3 w - - 0 1", B)["passed"] == 0


def test_black_passed_pawn_counts_from_its_own_side():
    assert feat("4k3/8/8/8/8/3p4/8/4K3 w - - 0 1", B)["passed"] == 60  # zwarte pion op d3 = relatieve rang 6


def test_pawn_chain_counts_protected_pawns():
    assert feat("4k3/8/8/8/3P4/2P5/8/4K3 w - - 0 1")["chain"] == 1


def test_utility_is_seen_from_white_and_in_pawns():
    start_white = MiddlegameUtility().board_value(chess.Board())
    start_black = MiddlegameUtility().board_value(chess.Board().mirror())  # zelfde stelling, zwart aan zet
    assert start_white == pytest.approx(0.1) and start_black == pytest.approx(-0.1)
    assert MiddlegameUtility().board_value(chess.Board("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1")) > 8


def test_agent_with_middlegame_utility_takes_a_free_queen():
    board = chess.Board("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1")
    agent = ChessAgent(MiddlegameUtility(), 5.0, depth=2, seed=1, timed=False)
    assert agent.calculate_move(board) == chess.Move.from_uci("d1d5")


def test_safety_filter_ignores_positional_terms():
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    plain = ChessAgent(MaterialUtility(), 5.0, depth=2, seed=1, timed=False)
    positional = ChessAgent(MiddlegameUtility(), 5.0, depth=2, seed=1, timed=False)
    assert positional._safe_moves(board) == plain._safe_moves(board)
    assert isinstance(positional.utility, MiddlegameUtility)  # de evaluatie is na afloop teruggezet


def test_bishop_pair_weight_is_used(monkeypatch):
    board = chess.Board("4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1")
    with_pair = evaluate_middlegame(board)
    monkeypatch.setattr(cfg, "MG_WEIGHTS", {**cfg.MG_WEIGHTS, "bishop_pair": 0})
    assert with_pair - evaluate_middlegame(board) == pytest.approx(30)


def test_king_in_the_centre_has_no_pawn_shield():
    f = feat("4k3/8/8/8/8/8/PPPPPPPP/4K3 w - - 0 1")
    assert f["shield"] == 0 and f["shield_missing"] == 0


def test_backward_pawn_with_support_is_not_backward():
    assert feat("4k3/8/8/4p3/8/3P4/4P3/4K3 w - - 0 1")["backward"] == 0


def test_weights_are_read_only():
    with pytest.raises(TypeError):
        cfg.MG_WEIGHTS["material"] = 2


def test_weights_file_replaces_weights_and_tempo(tmp_path, monkeypatch):
    for name in ("MG_WEIGHTS", "MG_TEMPO", "MG_WEIGHTS_FILE"):
        monkeypatch.setattr(cfg, name, getattr(cfg, name))  # na de test terugzetten
    path = tmp_path / "w.json"
    path.write_text(json.dumps({"gewichten": {**cfg.MG_WEIGHTS, "tempo": 25}}), encoding="utf-8")
    cfg.load_mg_weights(path)
    assert evaluate_middlegame(chess.Board()) == pytest.approx(25)
    with pytest.raises(TypeError):
        cfg.MG_WEIGHTS["material"] = 2
    path.write_text(json.dumps({"gewichten": {"material": 1.0, "tempo": 10}}), encoding="utf-8")
    with pytest.raises(ValueError):
        cfg.load_mg_weights(path)


def test_weights_file_via_environment_reaches_a_new_process(tmp_path):
    """Zo krijgen de workers van play_match (aparte processen) dezelfde gewichten."""
    path = tmp_path / "w.json"
    path.write_text(json.dumps({"gewichten": {**cfg.MG_WEIGHTS, "tempo": 25}}), encoding="utf-8")
    code = "from fiveaichess.heuristics import config; print(config.MG_TEMPO)"
    env = {**os.environ, "FIVEAICHESS_MG_WEIGHTS": str(path)}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT)
    assert out.stdout.strip() == "25", out.stderr

