"""Minimale UCI-engine voor tests: speelt de eerste legale zet.
Kent 'Skill Level' en meldt een naam, zoals Stockfish."""
import sys

import chess

board = chess.Board()
for line in sys.stdin:
    parts = line.split()
    if not parts:
        continue
    cmd = parts[0]
    if cmd == "uci":
        print("id name FakeFish 1.0")
        print("option name Skill Level type spin default 20 min 0 max 20")
        print("uciok")
    elif cmd == "isready":
        print("readyok")
    elif cmd == "ucinewgame":
        board = chess.Board()
    elif cmd == "position":
        args = parts[1:]
        if args[0] == "startpos":
            board = chess.Board()
            rest = args[1:]
        else:
            idx = args.index("moves") if "moves" in args else len(args)
            board = chess.Board(" ".join(args[1:idx]))
            rest = args[idx:]
        if rest and rest[0] == "moves":
            for m in rest[1:]:
                board.push_uci(m)
    elif cmd == "go":
        print(f"bestmove {next(iter(board.legal_moves)).uci()}")
    elif cmd == "quit":
        break
    sys.stdout.flush()
