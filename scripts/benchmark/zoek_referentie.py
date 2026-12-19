r"""Spec zoeklus snelheid, stap 0: referentie van de zoeker op vaste stellingen en diepte (zet, score, knopen, knopen/s).

    python scripts\benchmark\zoek_referentie.py --opslaan                  # referentie schrijven (reports/zoek_referentie.json)
    python scripts\benchmark\zoek_referentie.py --vergelijk                # opnieuw meten en vergelijken met de referentie
    python scripts\benchmark\zoek_referentie.py --profiel                  # cProfile: top 15 functies naar eigen tijd
    python scripts\benchmark\zoek_referentie.py --v0 --diepte 3 --bestand tests\zoeker\zoek_referentie.json --opslaan   # referentie van de tests

--vergelijk: zet en score moeten gelijk zijn (met ZOEK_SNEL aan mag alleen de zet bij gelijke score verschillen); knopen
en knopen/s worden getoond. De snelle zetordening staat standaard aan; FIVEAICHESS_ZOEK_SNEL=0 zet de oude zetordening terug.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXTRA = ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",  # mat in 1
         "4k3/8/8/8/8/8/4q3/4K2R w K - 0 1")  # wit staat schaak-achtig onder druk (dame naast koning)
HERHALING = ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1")  # stelling kwam al voor


def stellingen():
    import chess
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from meet_snelheid import FENS
    boards = [chess.Board(f) for f in FENS + EXTRA]
    fen, zetten = HERHALING
    b = chess.Board(fen)
    for m in zetten.split():
        b.push_uci(m)
    return boards + [b]


def meet(diepte=4, seed=1) -> list[dict]:
    """Zoekt elke stelling op een vaste diepte met een verse agent (vaste seed, met quiescence en TT, zoals de bot)."""
    from fiveaichess.agents.chess_agent import ChessAgent
    from fiveaichess.utilities.endgame_utility import EndgameUtility
    out = []
    for board in stellingen():
        agent = ChessAgent(EndgameUtility(), 60, depth=diepte, seed=seed, use_quiescence=True)
        t = time.perf_counter()
        move = agent.calculate_move(board)
        secs = time.perf_counter() - t
        out.append({"fen": board.fen(), "zet": move.uci(), "score": agent._last_root_score,
                    "knopen": agent.nodes, "seconden": round(secs, 3), "kps": round(agent.nodes / secs)})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--diepte", type=int, default=4)
    p.add_argument("--bestand", default=str(ROOT / "reports" / "zoek_referentie.json"))
    p.add_argument("--v0", action="store_true", help="beginwaarden (v0) zonder NNUE, zoals de tests")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--opslaan", action="store_true")
    g.add_argument("--vergelijk", action="store_true")
    g.add_argument("--profiel", action="store_true")
    args = p.parse_args(argv)
    if args.v0:
        os.environ["FIVEAICHESS_MG_WEIGHTS"] = "geen"  # vóór het importeren: config leest het bij het laden
    sys.path.insert(0, str(ROOT))

    if args.profiel:
        import cProfile
        import pstats
        pr = cProfile.Profile()
        pr.enable()
        meet(args.diepte)
        pr.disable()
        pstats.Stats(pr).sort_stats("tottime").print_stats(15)
        return
    nieuw = meet(args.diepte)
    pad = Path(args.bestand)
    if args.opslaan:
        pad.write_text(json.dumps({"diepte": args.diepte, "stellingen": nieuw}, indent=1), encoding="utf-8")
        print(f"referentie opgeslagen in {pad}")
    else:
        ref = json.loads(pad.read_text(encoding="utf-8"))["stellingen"]
        for r, n in zip(ref, nieuw):
            tekens = ("zet" if r["zet"] != n["zet"] else "") + (" score" if r["score"] != n["score"] else "")
            print(f"{'GELIJK' if not tekens else 'VERSCHIL:' + tekens:<18} knopen {r['knopen']:>7} -> {n['knopen']:>7}  "
                  f"kps {r['kps']:>6} -> {n['kps']:>6}")
        tot = lambda rows, k: sum(x[k] for x in rows)  # noqa: E731
        print(f"totaal knopen/s: {tot(ref, 'knopen') / tot(ref, 'seconden'):.0f} -> {tot(nieuw, 'knopen') / tot(nieuw, 'seconden'):.0f}")
    for x in nieuw:
        print(f"{x['zet']:<6} {x['score']:>8.2f} {x['knopen']:>7} knopen {x['kps']:>6} kps  {x['fen'][:40]}")


if __name__ == "__main__":
    main()
