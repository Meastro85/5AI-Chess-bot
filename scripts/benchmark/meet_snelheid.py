r"""Spec 10, acceptatie: de snelheid van de evaluatie en van de zoeker, voor huidig (zonder NNUE) en nieuw (met NNUE).

    python scripts\benchmark\meet_snelheid.py --nnue geen --oud
    python scripts\benchmark\meet_snelheid.py --nnue fiveaichess\gewichten\nnue_v2.json

--oud: het middenspel met alle 23 kenmerken (mobiliteit, koningsaanval), de bot van vóór spec 10: dat is de basislijn
"huidige bot met pion-cache" uit de spec. Zonder --oud en met --nnue geen meet je de kleine heuristiek van stap 1.

1. evaluate_game: gemiddelde tijd over 1 000 middenspelstellingen (p = 0), met een lege en met een warme pion-cache.
   Drempel: <= 120 us.
2. De zoeker: knopen per seconde bij iterative deepening tot diepte 4 (met quiescence) op 8 vaste stellingen.
   Drempel: >= de huidige bot.
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

FENS = ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1",
        "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R b KQkq - 2 5",
        "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 9",
        "2r3k1/1p3ppp/p2p4/3Pp3/1P2P3/P5P1/5P1P/2R3K1 b - - 0 1",
        "r2q2k1/pp3ppp/8/8/8/8/PP3PPP/R2Q1RK1 w - - 0 1",
        "6k1/5ppp/8/8/3r4/8/5PPP/3R2K1 b - - 0 1",
        "8/5pk1/8/8/8/8/5PPP/R5K1 w - - 0 1")


def middlegames(count, seed=1):
    import chess
    from fiveaichess.heuristics.endgame import blend
    rng, out = random.Random(seed), []
    while len(out) < count:
        board = chess.Board()
        for _ in range(rng.randint(12, 40)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over() and blend(board) == 0.0:
            out.append(board)
    return out


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nnue", required=True, metavar="PAD", help="nnue_v<n>.json, of 'geen' voor de huidige bot")
    p.add_argument("--oud", action="store_true", help="middenspel met alle 23 kenmerken (de bot van vóór spec 10)")
    p.add_argument("--aantal", type=int, default=1000)
    args = p.parse_args(argv)
    os.environ["FIVEAICHESS_NNUE"] = args.nnue  # vóór het importeren: config leest het bij het laden
    if args.oud:
        os.environ["FIVEAICHESS_MG_VOLLEDIG"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import chess
    from fiveaichess.agents.chess_agent import ChessAgent
    from fiveaichess.heuristics import config as cfg
    from fiveaichess.heuristics import middlegame
    from fiveaichess.heuristics.endgame import evaluate_game
    from fiveaichess.utilities.endgame_utility import EndgameUtility
    if args.nnue != "geen" and cfg.MG_NNUE is None:
        sys.exit(f"de NNUE uit {args.nnue} is niet geladen (zie de waarschuwing hierboven)")
    print(f"bot: {'met NNUE ' + Path(cfg.MG_NNUE_FILE).name if cfg.MG_NNUE else 'zonder NNUE'}"
          + (", middenspel met 23 kenmerken (vóór spec 10)" if cfg.MG_FULL else ""))

    boards = middlegames(args.aantal)
    result = {}
    for label in ("lege pion-cache", "warme pion-cache"):
        if label.startswith("lege"):
            middlegame._PAWN_CACHE.clear()
        t = time.perf_counter()
        for board in boards:
            evaluate_game(board)
        result[label] = (time.perf_counter() - t) / len(boards) * 1e6
        print(f"evaluate_game ({label}): {result[label]:.0f} us per stelling (drempel <= 120 us)")

    nodes = seconds = 0
    for fen in FENS:
        board = chess.Board(fen)
        assert board.is_valid(), fen
        agent = ChessAgent(EndgameUtility(), 3600, depth=4, seed=1, timed=True, use_quiescence=True)
        t = time.perf_counter()
        agent.calculate_move(board)
        seconds += time.perf_counter() - t
        nodes += agent.nodes
    result["knopen_per_s"] = nodes / seconds
    print(f"zoeker: {nodes} knopen in {seconds:.1f} s = {result['knopen_per_s']:.0f} knopen/s (diepte 4, 8 stellingen)")
    return result


if __name__ == "__main__":
    main()
