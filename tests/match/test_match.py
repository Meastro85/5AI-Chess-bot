import io
import json
import random
import subprocess
import sys
from pathlib import Path

import chess
import chess.pgn
import pytest

from fiveaichess.agents.chess_agent import ChessAgent
from fiveaichess.match.wedstrijd import (
    CSV_FIELDS,
    StockfishPlayer,
    append_results_csv,
    bot_move_function,
    break_even_level,
    play_game,
    random_opening,
    random_player,
    run_match,
    summarize,
    to_pgn,
)
from fiveaichess.utilities.material_utility import MaterialUtility

ROOT = Path(__file__).resolve().parents[2]
FAKE_ENGINE = [sys.executable, str(Path(__file__).with_name("fake_uci_engine.py"))]


def scripted(*uci_moves):
    """Speler die een vast rijtje zetten afspeelt."""
    it = iter(uci_moves)
    return lambda board: chess.Move.from_uci(next(it))


# --- summarize / interval ---

def test_all_wins_gives_score_one_and_zero_width_interval():
    s = summarize([1.0] * 10)
    assert (s.games, s.wins, s.draws, s.losses) == (10, 10, 0, 0)
    assert s.score == 1.0 and s.low == 1.0 and s.high == 1.0


def test_half_wins_half_losses_gives_half():
    s = summarize([1.0] * 5 + [0.0] * 5)
    assert s.score == 0.5
    assert s.low < 0.5 < s.high


def test_draws_are_counted_and_score_is_correct():
    s = summarize([1.0, 0.5, 0.5, 0.0])
    assert (s.wins, s.draws, s.losses) == (1, 2, 1)
    assert s.score == 0.5


def test_interval_is_wide_for_few_games_and_seeded():
    s10 = summarize([1.0] * 9 + [0.0])
    s100 = summarize([1.0] * 90 + [0.0] * 10)
    assert s10.score == s100.score == 0.9
    assert (s10.high - s10.low) > (s100.high - s100.low)  # meer partijen = smaller
    assert summarize([1.0] * 9 + [0.0], seed=5) == summarize([1.0] * 9 + [0.0], seed=5)


def test_summarize_needs_games():
    with pytest.raises(ValueError):
        summarize([])


def test_break_even_level():
    s = lambda score: summarize([1.0] * int(score * 10) + [0.0] * (10 - int(score * 10)))  # noqa: E731
    assert break_even_level({0: s(1.0), 2: s(0.8), 4: s(0.5), 6: s(0.2)}) == 4
    assert break_even_level({0: s(0.3), 2: s(0.1)}) is None


# --- openingen ---

def test_random_opening_is_seeded_and_not_over():
    a = random_opening(random.Random("1-0"), 4)
    b = random_opening(random.Random("1-0"), 4)
    assert a == b and len(a) == 4
    board = chess.Board()
    for m in a:
        board.push(m)
    assert not board.is_game_over()


# --- een partij ---

def test_game_scored_from_bot_perspective_black_wins():
    # Dwaas mat: 1.f3 e5 2.g4 Qh4#, de bot speelt zwart en wint
    opponent = scripted("f2f3", "g2g4")
    bot = scripted("e7e5", "d8h4")
    game = play_game(bot, opponent, bot_white=False)
    assert game.result == "0-1"
    assert game.score == 1.0
    assert game.plies == 4 and not game.truncated


def test_game_scored_from_bot_perspective_bot_loses():
    bot = scripted("f2f3", "g2g4")
    opponent = scripted("e7e5", "d8h4")
    game = play_game(bot, opponent, bot_white=True)
    assert game.result == "0-1"
    assert game.score == 0.0


def test_claimable_draw_is_not_forced_if_player_declines_it():
    opening = [chess.Move.from_uci(move) for move in
               ["g1f3", "g8f6", "f3g1", "f6g8"] * 2]
    game = play_game(scripted("e2e4"), scripted("e7e5"), bot_white=True,
                     opening=opening, max_plies=10)

    assert game.moves[-2:] == [chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5")]
    assert not game.claimed_draw and game.truncated


def test_valid_draw_claim_ends_the_game_without_playing_another_move():
    opening = [chess.Move.from_uci(move) for move in
               ["g1f3", "g8f6", "f3g1", "f6g8"] * 2]
    game = play_game(lambda board: None, scripted("e7e5"), bot_white=True,
                     opening=opening)

    assert game.result == "1/2-1/2" and game.score == 0.5
    assert game.claimed_draw and not game.truncated
    assert game.plies == len(opening)


def test_invalid_draw_claim_raises():
    with pytest.raises(ValueError, match="Ongeldige remiseclaim van bot"):
        play_game(lambda board: None, scripted("e7e5"), bot_white=True)


def test_truncated_game_counts_as_draw():
    rng = random.Random(3)
    game = play_game(random_player(rng), random_player(rng), True, max_plies=4)
    assert game.truncated and game.result == "1/2-1/2" and game.score == 0.5
    assert game.plies == 4


def test_illegal_move_raises():
    with pytest.raises(ValueError, match="Illegale zet van tegenstander"):
        play_game(scripted("e2e4"), scripted("e2e4"), bot_white=True)


def test_opening_is_played_before_the_players_move():
    opening = [chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5")]
    game = play_game(scripted("g1f3", "b1c3"), scripted("b8c6", "g8f6"), True,
                     opening=opening, max_plies=6)
    assert game.moves[:2] == opening
    assert game.plies == 6


# --- een match ---

def test_match_is_reproducible_and_openings_are_paired():
    def play(seed):
        r1, r2 = random.Random(7), random.Random(8)
        return run_match(random_player(r1), random_player(r2), games=4, seed=seed,
                         max_plies=40)

    a, b = play(1), play(1)
    assert [g.moves for g in a] == [g.moves for g in b]
    # partij 0 en 1 (en 2 en 3): dezelfde opening, omgewisselde kleuren
    assert a[0].opening == a[1].opening and a[2].opening == a[3].opening
    assert a[0].opening != a[2].opening
    assert [g.bot_white for g in a] == [True, False, True, False]


def test_chess_agent_plays_a_match_and_wins_against_random():
    agent = ChessAgent(MaterialUtility(), 5.0, depth=2, seed=1)
    rng = random.Random(1)
    games = run_match(bot_move_function(agent, 0.05), random_player(rng), games=2,
                      max_plies=80)
    assert sum(g.score for g in games) >= 1.0  # minstens de helft
    assert all(g.plies <= 80 for g in games)


def test_callbacks_are_called():
    started, finished = [], []
    run_match(random_player(random.Random(1)), random_player(random.Random(2)), games=2,
              max_plies=10, on_new_game=started.append,
              on_game_done=lambda i, g: finished.append(i))
    assert started == [0, 1] and finished == [0, 1]


# --- PGN en logboek ---

def test_pgn_roundtrip():
    opening = [chess.Move.from_uci("f2f3"), chess.Move.from_uci("e7e5")]
    game = play_game(scripted("g2g4"), scripted("d8h4"), True, opening=opening)
    pgn = to_pgn(game, "ChessAgent", "FakeFish", 3, {"SkillLevel": "2"})
    text = str(pgn)
    back = chess.pgn.read_game(io.StringIO(text))
    assert back.headers["Result"] == "0-1"
    assert back.headers["White"] == "ChessAgent" and back.headers["SkillLevel"] == "2"
    assert list(back.mainline_moves()) == game.moves


def test_csv_header_written_once(tmp_path):
    path = tmp_path / "sub" / "results.csv"
    append_results_csv(path, {"skill": 0, "score": "0.9"})
    append_results_csv(path, {"skill": 2, "score": "0.5"})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == CSV_FIELDS
    assert len(lines) == 3


# --- Stockfish-speler met een nep-engine ---

def test_stockfish_player_with_fake_engine():
    with StockfishPlayer(FAKE_ENGINE, skill=3, move_time=0.05) as sf:
        assert sf.name == "FakeFish 1.0"
        sf.new_game(0)
        board = chess.Board()
        assert sf.move(board) in board.legal_moves
        sf.new_game(1)
        assert sf.move(board) in board.legal_moves


def test_cli_end_to_end_with_fake_engine(tmp_path):
    out, csv_path = tmp_path / "m.pgn", tmp_path / "r.csv"
    cmd = [sys.executable, str(ROOT / "scripts" / "match" / "play_match.py"),
           "--stockfish", FAKE_ENGINE[1], "--skills", "0,1", "--games", "2",
           "--bot-time", "0.05", "--bot-depth", "2", "--max-plies", "30",
           "--out", str(out), "--csv", str(csv_path), "--label", "test"]
    # de nep-engine is een python-script: start hem via een wrapper-opdracht
    wrapper = tmp_path / ("fake.bat" if sys.platform == "win32" else "fake.sh")
    if sys.platform == "win32":
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{FAKE_ENGINE[1]}"\r\n')
    else:
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_ENGINE[1]}"\n')
        wrapper.chmod(0o755)
    cmd[cmd.index("--stockfish") + 1] = str(wrapper)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "Break-even niveau" in result.stdout
    assert out.read_text(encoding="utf-8").count("[Event ") == 4  # 2 niveaus x 2 partijen
    assert len(csv_path.read_text(encoding="utf-8").splitlines()) == 3  # kop + 2 niveaus


def test_cli_profile_options_are_applied_and_validated(tmp_path):
    wrapper = tmp_path / ("fake.bat" if sys.platform == "win32" else "fake.sh")
    if sys.platform == "win32":
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{FAKE_ENGINE[1]}"\r\n')
    else:
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_ENGINE[1]}"\n')
        wrapper.chmod(0o755)
    cmd = [sys.executable, str(ROOT / "scripts" / "match" / "play_match.py"), "--stockfish", str(wrapper), "--skills", "0",
           "--games", "2", "--bot-time", "0.05", "--bot-depth", "2", "--max-plies", "30", "--bot-opening",
           "--white-profile", "english", "--black-profile", "caro,french",
           "--out", str(tmp_path / "m.pgn"), "--csv", str(tmp_path / "r.csv")]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "wit: english; zwart tegen e4: caro,french" in result.stdout
    cmd[cmd.index("caro,french")] = "pirc"
    assert subprocess.run(cmd, capture_output=True, text=True).returncode == 2


def test_cli_rejects_bad_arguments():
    script = str(ROOT / "scripts" / "match" / "play_match.py")
    for bad in (["--stockfish", "x", "--games", "3"], ["--stockfish", "x", "--skills", "25"]):
        r = subprocess.run([sys.executable, script, *bad], capture_output=True, text=True)
        assert r.returncode == 2


def test_cli_workers_gives_same_games_as_sequential(tmp_path):
    wrapper = tmp_path / ("fake.bat" if sys.platform == "win32" else "fake.sh")
    if sys.platform == "win32":
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{FAKE_ENGINE[1]}"\r\n')
    else:
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_ENGINE[1]}"\n')
        wrapper.chmod(0o755)
    pgns = {}
    for workers in ("1", "2"):
        out = tmp_path / f"m{workers}.pgn"
        cmd = [sys.executable, str(ROOT / "scripts" / "match" / "play_match.py"), "--stockfish", str(wrapper), "--skills", "0",
               "--games", "4", "--bot-fixed-depth", "2", "--max-plies", "30", "--workers", workers,
               "--out", str(out), "--csv", str(tmp_path / "r.csv")]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stderr
        pgns[workers] = out.read_text(encoding="utf-8")
    assert pgns["1"].count("[Event ") == 4
    # zelfde openingen en kleuren, in dezelfde volgorde, ongeacht het aantal workers
    openings = lambda t: [l for l in t.splitlines() if l.startswith(("[White ", "[Black "))]
    assert openings(pgns["1"]) == openings(pgns["2"])
    assert subprocess.run([sys.executable, str(ROOT / "scripts" / "match" / "play_match.py"), "--stockfish", "x",
                           "--workers", "0"], capture_output=True).returncode == 2


def test_cli_bot_endgame_option(tmp_path):
    wrapper = tmp_path / ("fake.bat" if sys.platform == "win32" else "fake.sh")
    if sys.platform == "win32":
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{FAKE_ENGINE[1]}"\r\n')
    else:
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_ENGINE[1]}"\n')
        wrapper.chmod(0o755)
    cmd = [sys.executable, str(ROOT / "scripts" / "match" / "play_match.py"), "--stockfish", str(wrapper), "--skills", "0",
           "--games", "2", "--bot-fixed-depth", "2", "--max-plies", "30", "--bot-endgame",
           "--out", str(tmp_path / "m.pgn"), "--csv", str(tmp_path / "r.csv")]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "met middenspel- en eindspel-evaluatie" in result.stdout


def test_cli_mg_weights_option(tmp_path):
    wrapper = tmp_path / ("fake.bat" if sys.platform == "win32" else "fake.sh")
    if sys.platform == "win32":
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{FAKE_ENGINE[1]}"\r\n')
    else:
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_ENGINE[1]}"\n')
        wrapper.chmod(0o755)
    from fiveaichess.heuristics import config as cfg
    weights = tmp_path / "mg_weights_v1.json"
    weights.write_text(json.dumps({"gewichten": {**cfg.MG_WEIGHTS, "tempo": 25}}), encoding="utf-8")
    csv_path = tmp_path / "r.csv"
    cmd = [sys.executable, str(ROOT / "scripts" / "match" / "play_match.py"), "--stockfish", str(wrapper), "--skills", "0",
           "--games", "2", "--bot-fixed-depth", "2", "--max-plies", "30", "--bot-endgame", "--workers", "2",
           "--mg-gewichten", str(weights), "--label", "v1", "--out", str(tmp_path / "m.pgn"), "--csv", str(csv_path)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "middenspelgewichten mg_weights_v1.json" in result.stdout
    assert "v1 [mg: mg_weights_v1.json]" in csv_path.read_text(encoding="utf-8")
    cmd[cmd.index(str(weights))] = str(tmp_path / "bestaat_niet.json")
    assert subprocess.run(cmd, capture_output=True, text=True).returncode == 2

