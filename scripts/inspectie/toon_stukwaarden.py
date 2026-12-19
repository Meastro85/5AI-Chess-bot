"""Hoeveel vindt de evaluatie elk stuk waard? Wit mist telkens één stuk in de beginstelling; zwart aan zet.

    python scripts\inspectie\toon_stukwaarden.py --nnue fiveaichess\gewichten\nnue_v3.json
    python scripts\inspectie\toon_stukwaarden.py --nnue geen --oud
"""
import argparse
import os
import sys
from pathlib import Path

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"
MISSING = {"pion (e2)": "rnbqkbnr/pppppppp/8/8/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
           "paard (g1)": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKB1R b KQkq - 0 1",
           "loper (f1)": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQK1NR b KQkq - 0 1",
           "toren (h1)": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 b Qkq - 0 1",
           "dame (d1)": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR b KQkq - 0 1"}


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nnue", required=True, metavar="PAD", help="nnue_v<n>.json, of 'geen'")
    p.add_argument("--oud", action="store_true", help="middenspel met alle 23 kenmerken (de bot van vóór spec 10)")
    args = p.parse_args(argv)
    os.environ["FIVEAICHESS_NNUE"] = args.nnue
    if args.oud:
        os.environ["FIVEAICHESS_MG_VOLLEDIG"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import chess
    from fiveaichess.heuristics.endgame import evaluate_game
    base = evaluate_game(chess.Board(START))
    values = {name: evaluate_game(chess.Board(fen)) - base for name, fen in MISSING.items()}
    pawn = values["pion (e2)"]
    for name, v in values.items():
        print(f"wit mist {name:<12} {v:7.0f} cp  ({v / pawn:4.1f} pionnen)")
    return values


if __name__ == "__main__":
    main()
