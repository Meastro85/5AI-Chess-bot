r"""Een oude nnue_klaar*.csv omzetten naar het schema van de nieuwe pipeline (spec_datapipeline_300m).

    python scripts\zet_csv_om.py --in data\dataset\nnue_klaar_volledig.csv --uit C:\chessdata\kenmerken\volledig_oud
    python scripts\data_exporteer.py --bron C:\chessdata\kenmerken\volledig_oud --kenmerken volledig --versie oud

De NNUE-indices en hashes komen uit de FEN; groep en deel blijven zoals ze waren (dezelfde split als toen); de herhaalde
eindspelrijen vallen weg (het export geeft ze een gewicht). Zo blijven oude runs reproduceerbaar.
Nodig: pip install pyarrow numpy
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fiveaichess.pipeline import csv_omzetten  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="csv", required=True)
    p.add_argument("--uit", required=True)
    p.add_argument("--kenmerken", choices=["volledig", "goedkoop"], default="volledig")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args(argv)
    print(f"{csv_omzetten(args.csv, args.uit, args.kenmerken, args.workers)} rijen naar {args.uit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
