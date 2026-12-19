"""Toont wat het netwerk later leert (ticket 12 en 13), voor één stelling.

Invoer (x):  de features van de heuristic na elke legale zet.
Doel (y):    de beoordeling van Stockfish van de stelling na die zet. Stockfish
             kiest hier nooit een zet, hij geeft alleen een cijfer.
Leren:       het netwerk moet uit x het cijfer y voorspellen. Het verschil tussen
             de rangschikking van de heuristic en die van Stockfish is de fout
             (regret) die het netwerk moet verkleinen.

Gebruik: python scripts/inspectie/toon_trainingsdata.py [--fen "<fen>"] [--stockfish "<pad>"]
Zonder Stockfish staat de y-kolom op '-'.
"""
import argparse
import os

import chess
import chess.engine

from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics.opening import general_features, move_score, opponent_state, profile_score

START = "r1bqkbnr/pppp1ppp/2n5/4p3/2P5/2N5/PP1PPPPP/R1BQKBNR w KQkq - 2 3"  # 1.c4 e5 2.Pc3 Pc6


def rows(board, engine, depth):
    color = board.turn
    out = []
    for move in board.legal_moves:
        after = board.copy(stack=False)
        after.push(move)
        x = general_features(after, color)
        x["profiel"] = profile_score(after, color)
        y = None
        if engine:
            info = engine.analyse(after, chess.engine.Limit(depth=depth))
            y = info["score"].pov(color).score(mate_score=10_000)  # centipion, vanuit de speler
        out.append((board.san(move), x, move_score(board, move), y))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fen", default=START)
    p.add_argument("--stockfish", default=os.getenv("STOCKFISH_PATH"))
    p.add_argument("--depth", type=int, default=8)
    a = p.parse_args()
    board = chess.Board(a.fen)
    engine = chess.engine.SimpleEngine.popen_uci(a.stockfish) if a.stockfish else None
    try:
        data = rows(board, engine, a.depth)
    finally:
        if engine:
            engine.quit()
    print(board, "\n")
    print("toestand tegenstander:", opponent_state(board, board.turn), "\n")
    names = list(data[0][1])
    print("x = features:", ", ".join(names))
    print("y = Stockfish-score in centipion (vanuit de speler aan zet)\n")
    print(f"{'zet':6}" + "".join(f"{n[:9]:>10}" for n in names) + f"{'heur.':>8}{'y':>8}")
    for san, x, h, y in sorted(data, key=lambda r: -r[2])[:12]:
        print(f"{san:6}" + "".join(f"{x[n]:10.1f}" for n in names) + f"{h:8.2f}{y if y is not None else '-':>8}")
    if all(d[3] is not None for d in data):
        best = max(d[3] for d in data)
        top = max(data, key=lambda d: d[2])
        print(f"\nheuristic kiest {top[0]}; Stockfish-score {top[3]}, beste {best}: regret = {best - top[3]} cp")
        print("Het netwerk wordt getraind om die regret over veel stellingen klein te maken.")
    print("\nGewichten die het netwerk later kan bijsturen:", {k: v for k, v in cfg.GENERAL.items()})


if __name__ == "__main__":
    main()
