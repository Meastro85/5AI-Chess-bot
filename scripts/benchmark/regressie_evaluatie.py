r"""Spec 12, stap 0: bewaakt dat de snelheidsstappen de evaluatie en de zoekscore niet veranderen.

    python scripts\benchmark\regressie_evaluatie.py --maak --nnue geen --oud              (basislijn)
    python scripts\benchmark\regressie_evaluatie.py --maak --nnue fiveaichess\gewichten\nnue_v5.json
    python scripts\benchmark\regressie_evaluatie.py --maak --nnue geen                    (goedkope set)

Daarna, na elke stap, dezelfde commando's met --controleer i.p.v. --maak. De referentie staat per configuratie in
reports/referenties/regressie_<label>.json. Evaluaties en kenmerken mogen alleen afrondingsverschillen hebben; de zoekscore op
vaste diepte moet gelijk zijn op afronding na (de zet mag alleen verschillen als de score gelijk is).
"""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# randgevallen: mat, pat, en passant, promotie (met en zonder slag), rokade, ongelijke lopers, verkeerde loper,
# dame tegen pion op de 7e rij, schaak, K+P tegen K
EXTRA_FENS = (
    "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
    "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "8/P5k1/8/8/8/8/6K1/8 w - - 0 1",
    "1r4k1/P7/8/8/8/8/6K1/8 w - - 0 1",
    "r3k2r/pppq1ppp/2npbn2/4p3/4P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 1",
    "8/5k2/3b1p2/5P2/2B5/8/4K3/8 w - - 0 1",
    "7k/8/7P/8/8/8/3B4/6K1 w - - 0 1",
    "8/8/8/8/2Q5/8/p1k5/7K w - - 0 1",
    "rnbqkbnr/ppp2ppp/8/1B1pp3/4P3/8/PPPP1PPP/RNBQK1NR b KQkq - 1 3",
    "8/8/4k3/8/4P3/4K3/8/8 w - - 0 1",
)
SEARCH_EXTRA = EXTRA_FENS[2:6] + (EXTRA_FENS[9],)


def positions(count, seed=12):
    """Willekeurige partijen afgebroken na 4 tot 140 plies: alle fasen, ook eindspelen."""
    import chess
    rng, out = random.Random(seed), [chess.Board(f) for f in EXTRA_FENS]
    while len(out) < count:
        board = chess.Board()
        for _ in range(rng.randint(4, 140)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        out.append(board)
    return out


def measure(count):
    import chess
    from fiveaichess.agents.chess_agent import ChessAgent
    from fiveaichess.heuristics import config as cfg
    from fiveaichess.heuristics import middlegame
    from fiveaichess.heuristics.endgame import endgame_features, evaluate_game
    from fiveaichess.utilities.endgame_utility import EndgameUtility
    from meet_snelheid import FENS

    middlegame._PAWN_CACHE.clear()
    evals = []
    for board in positions(count):
        row = {"fen": board.fen(), "eval": evaluate_game(board)}
        for color, name in ((chess.WHITE, "w"), (chess.BLACK, "b")):
            row["mg_" + name] = middlegame.features(board, color)
            row["cheap_" + name] = middlegame.cheap_features(board, color)
            row["eg_" + name] = endgame_features(board, color)
        if cfg.MG_NNUE is not None:
            row["heads"] = list(cfg.MG_NNUE.heads(board))
        evals.append(row)
    searches = []
    for fen in FENS + SEARCH_EXTRA:
        agent = ChessAgent(EndgameUtility(), 3600, depth=3, seed=1, use_quiescence=True)
        move = agent.calculate_move(chess.Board(fen))
        searches.append({"fen": fen, "move": move.uci(), "score": agent._last_root_score, "nodes": agent.nodes})
    return {"evals": evals, "searches": searches}


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6)


def compare(ref, new):
    """Lijst van (grootte, beschrijving) van elke afwijking."""
    diffs = []
    for r, n in zip(ref["evals"], new["evals"]):
        assert r["fen"] == n["fen"], "andere testset: maak de referentie opnieuw"
        for key, value in r.items():
            if key == "fen":
                continue
            pairs = ([(key, value, n[key])] if isinstance(value, float) else
                     [(f"{key}[{i}]", a, b) for i, (a, b) in enumerate(zip(value, n[key]))] if isinstance(value, list) else
                     [(f"{key}.{k}", v, n[key].get(k, float("nan"))) for k, v in value.items()])
            for what, a, b in pairs:
                if not close(a, b):
                    diffs.append((abs(a - b), f"{what}: {a} -> {b}   {r['fen']}"))
    for r, n in zip(ref["searches"], new["searches"]):
        if not math.isclose(r["score"], n["score"], abs_tol=1e-4):  # pionnen; float32 in de NNUE-accumulator
            diffs.append((abs(r["score"] - n["score"]), f"zoekscore {r['score']} -> {n['score']}   {r['fen']}"))
        elif r["move"] != n["move"]:
            print(f"  andere zet bij gelijke score ({r['score']}): {r['move']} -> {n['move']}   {r['fen']}")
    return diffs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--maak", action="store_true", help="schrijf de referentie (op de code van vóór de stap)")
    mode.add_argument("--controleer", action="store_true", help="vergelijk met de referentie")
    p.add_argument("--nnue", required=True, metavar="PAD", help="nnue_v<n>.json, of 'geen'")
    p.add_argument("--oud", action="store_true", help="middenspel met alle 23 kenmerken (de basislijn)")
    p.add_argument("--aantal", type=int, default=2000)
    args = p.parse_args(argv)
    os.environ["FIVEAICHESS_NNUE"] = args.nnue  # vóór het importeren: config leest het bij het laden
    if args.oud:
        os.environ["FIVEAICHESS_MG_VOLLEDIG"] = "1"
    sys.path.insert(0, str(ROOT))
    label = "basislijn" if args.oud else Path(args.nnue).stem if args.nnue != "geen" else "goedkoop"
    path = ROOT / "reports" / "referenties" / f"regressie_{label}.json"

    result = measure(args.aantal)
    if args.maak:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result))
        print(f"referentie geschreven: {path} ({len(result['evals'])} stellingen, {len(result['searches'])} zoektests)")
        return 0
    diffs = compare(json.loads(path.read_text()), result)
    print(f"{label}: {len(result['evals'])} stellingen en {len(result['searches'])} zoektests gecontroleerd, "
          f"{len(diffs)} afwijkingen")
    for size, text in sorted(diffs, reverse=True)[:5]:
        print(f"  {size:.6g}  {text}")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
