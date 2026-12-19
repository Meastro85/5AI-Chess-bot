"""Maak een HTML-grafiek van de zoekdiepte per zet uit een PGN van play_match.py.

    python scripts\\match\\plot_diepte.py reports\\match_180+2.pgn
    python scripts\\match\\plot_diepte.py reports\\En_Croissant_Logger\\uci_diepte.jsonl      (logboek van de bot als UCI-engine, bv. in En Croissant)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fiveaichess.match.diepte_grafiek import pgn_uit_log, schrijf_grafiek  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("pgn", help="PGN uit play_match.py, of het .jsonl-logboek van de UCI-engine")
p.add_argument("--tegenstander", default=None, help="naam van de tegenstander voor partijen in het logboek waar die niet in staat")
p.add_argument("--out", default=None, help="HTML-bestand (standaard naast de PGN)")
args = p.parse_args()
pgn = args.pgn
if pgn.lower().endswith(".jsonl"):
    pgn = str(pgn_uit_log(pgn, Path(pgn).with_suffix(".pgn"), args.tegenstander))
    print("PGN met diepte en klok:", pgn)
print("Grafiek:", schrijf_grafiek(pgn, args.out))
