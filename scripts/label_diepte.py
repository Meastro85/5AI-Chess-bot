"""Ticket 13 fase 2b: per stelling de stabiliteitsdiepte bepalen met Stockfish (het label voor de diepte-uitvoer).

Eén zoekrun per stelling tot --depth-ref (nooit meer dan 50). De stabiliteitsdiepte is de kleinste diepte vanaf
waar de cp binnen --tol van de cp op de referentiediepte blijft en de beste zet niet meer verandert.

Eerst een proef om de tijd te meten, daarna alles (hervatbaar: stellingen met een label worden overgeslagen):
    python scripts\\label_diepte.py --stockfish "<pad>" --limit 200
    python scripts\\label_diepte.py --stockfish "<pad>" --workers 4
Uitvoer: data/dataset/middenspel_diepte.csv (fen, diepte_nodig, diepte_ref, niet_stabiel).
"""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine

MAX_DEPTH = 50
FIELDS = ("fen", "diepte_nodig", "diepte_ref", "niet_stabiel")
_engine = None


def stability_depth(history, tol: int = 30) -> tuple[int, int, bool]:
    """(diepte_nodig, diepte_ref, niet_stabiel) uit [(diepte, cp, beste_zet), ...] op oplopende diepte.

    Elke diepte vanaf `diepte_nodig` tot en met de referentie (de laatste) heeft cp binnen `tol` van de referentie
    en dezelfde beste zet. Is zelfs de op één na laatste diepte niet stabiel, dan is het label de referentie en
    `niet_stabiel` waar.
    """
    ref_depth, ref_cp, ref_move = history[-1]
    needed = ref_depth
    for depth, cp, move in reversed(history):
        if abs(cp - ref_cp) > tol or move != ref_move:
            break
        needed = depth
    return needed, ref_depth, needed == ref_depth and len(history) > 1


def init_worker(path, threads, hash_mb):
    global _engine
    _engine = chess.engine.SimpleEngine.popen_uci(path)
    _engine.configure({"Threads": threads, "Hash": hash_mb})


def label(fen_and_args):
    fen, depth_ref, tol = fen_and_args
    board = chess.Board(fen)
    per_depth = {}
    with _engine.analysis(board, chess.engine.Limit(depth=depth_ref)) as analysis:
        for info in analysis:
            if "score" in info and "pv" in info and "depth" in info and "upperbound" not in info and "lowerbound" not in info:
                per_depth[info["depth"]] = (info["depth"], info["score"].white().score(mate_score=10000), info["pv"][0])
    history = [per_depth[d] for d in sorted(per_depth)]
    needed, ref, unstable = stability_depth(history, tol)
    return {"fen": fen, "diepte_nodig": needed, "diepte_ref": ref, "niet_stabiel": int(unstable)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stockfish", default=os.getenv("STOCKFISH_PATH"))
    p.add_argument("--data", default="data/dataset/middenspel_klaar.csv")
    p.add_argument("--out", default="data/dataset/middenspel_diepte.csv")
    p.add_argument("--depth-ref", type=int, default=30, help=f"referentiediepte (hoogstens {MAX_DEPTH})")
    p.add_argument("--tol", type=int, default=30, help="toegestane afwijking in cp ten opzichte van de referentie")
    p.add_argument("--workers", type=int, default=1, help="processen tegelijk (houd het onder je vrije CPU-kernen)")
    p.add_argument("--threads", type=int, default=1, help="threads per Stockfish")
    p.add_argument("--hash", type=int, default=64, help="hash per Stockfish (MB)")
    p.add_argument("--limit", type=int, default=None, help="alleen de eerste N nog te labelen stellingen (proef)")
    args = p.parse_args(argv)
    if not 2 <= args.depth_ref <= MAX_DEPTH:
        p.error(f"--depth-ref moet tussen 2 en {MAX_DEPTH} liggen (dieper kost te veel tijd en ruimte)")
    if not args.stockfish:
        p.error("geef het pad naar Stockfish op met --stockfish of via STOCKFISH_PATH")
    return args


def todo(data, out, limit=None):
    done = set()
    if Path(out).is_file():
        with open(out, newline="", encoding="utf-8") as f:
            done = {r["fen"] for r in csv.DictReader(f)}
    with open(data, newline="", encoding="utf-8") as f:
        fens = [r["fen"] for r in csv.DictReader(f) if r["fen"] not in done]
    return fens[:limit] if limit else fens


def main(argv=None) -> int:
    args = parse_args(argv)
    fens = todo(args.data, args.out, args.limit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.is_file()
    print(f"{len(fens)} stellingen te labelen tot diepte {args.depth_ref}")
    start = time.time()
    with open(out, "a", newline="", encoding="utf-8") as f, ProcessPoolExecutor(
            args.workers, initializer=init_worker, initargs=(args.stockfish, args.threads, args.hash)) as pool:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        jobs = ((fen, args.depth_ref, args.tol) for fen in fens)
        for i, row in enumerate(pool.map(label, jobs, chunksize=1), start=1):
            writer.writerow(row)
            f.flush()  # hervatbaar: wat klaar is staat er
            if i % 20 == 0 or i == len(fens):
                per = (time.time() - start) / i
                print(f"{i}/{len(fens)}  {per:.1f} s per stelling, nog ongeveer {per * (len(fens) - i) / 60:.0f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
