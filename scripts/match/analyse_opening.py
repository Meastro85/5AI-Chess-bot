"""Meet de openingskwaliteit van de bot uit PGN-bestanden van scripts/match/play_match.py.

Per partij kijkt dit naar de stelling 10 zetten (20 plies) nadat de willekeurige
opening eindigde, vanuit de bot ("ChessAgent"):
- materiaalverschil t.o.v. het begin van de bot (verloren/gewonnen materiaal);
- aantal ontwikkelde lichte stukken;
- of de bot gerokeerd heeft;
- en bij --opening-plies 0: hoe vaak de bot als wit met 1.c4 (Engels) of 1.e4 (Italiaans) begint.

Gebruik: python scripts/match/analyse_opening.py reports/match_a.pgn reports/match_b.pgn
"""
import argparse
import sys
from pathlib import Path

import chess
import chess.pgn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fiveaichess.heuristics.opening import HOME_MINORS, VALUES, _castled  # noqa: E402

BOT = "ChessAgent"
LOOKAHEAD = 20  # plies na het einde van de willekeurige opening


def material(board: chess.Board, color: bool) -> int:
    own = sum(VALUES[pt] * len(board.pieces(pt, color)) for pt in range(1, 6))
    theirs = sum(VALUES[pt] * len(board.pieces(pt, not color)) for pt in range(1, 6))
    return own - theirs


def analyse(path: str) -> dict:
    rows, first_moves, white_games = [], {"c2c4": 0, "e2e4": 0}, 0
    with open(path, encoding="utf-8") as handle:
        while game := chess.pgn.read_game(handle):
            bot = chess.WHITE if game.headers["White"] == BOT else chess.BLACK
            board, nodes, opening_len = game.board(), list(game.mainline()), 0
            for i, node in enumerate(nodes):
                if "willekeurige opening" in node.comment:
                    opening_len = i + 1
            for node in nodes[:opening_len]:
                board.push(node.move)
            start = material(board, bot)
            if bot == chess.WHITE and opening_len == 0 and nodes:
                white_games += 1
                first_moves[nodes[0].move.uci()] = first_moves.get(nodes[0].move.uci(), 0) + 1
            for node in nodes[opening_len:opening_len + LOOKAHEAD]:
                board.push(node.move)
            minors = board.pieces(chess.KNIGHT, bot) | board.pieces(chess.BISHOP, bot)
            rows.append({
                "delta": material(board, bot) - start,
                "developed": sum(1 for sq in minors if sq not in HOME_MINORS[bot]),
                "castled": _castled(board, bot),
            })
    n = len(rows)
    return {
        "partijen": n,
        "gem. materiaalverschil": sum(r["delta"] for r in rows) / n,
        "partijen met -2 of slechter": sum(r["delta"] <= -2 for r in rows),
        "gem. ontwikkelde stukken": sum(r["developed"] for r in rows) / n,
        "gerokeerd": sum(r["castled"] for r in rows),
        "1.c4 / 1.e4 als wit": f"{first_moves['c2c4']} / {first_moves['e2e4']} van {white_games}"
        if white_games else "n.v.t. (willekeurige opening)",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pgn", nargs="+")
    for path in parser.parse_args().pgn:
        print(f"\n{path}")
        for key, value in analyse(path).items():
            print(f"  {key}: {value:.2f}" if isinstance(value, float) else f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
