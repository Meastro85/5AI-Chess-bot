"""Maak trainingsdata uit de Lichess-evaluaties (ticket 12). Er wordt niets gedownload: de dataset wordt gestreamd.

Eerst het teken van `cp` controleren (kost ongeveer een minuut):
    python scripts\\maak_dataset.py --controleer-teken
Daarna de dataset maken (vul uit wat de controle meldt: wit of aan-zet):
    python scripts\\maak_dataset.py --cp-van wit --aantal 20000

Nodig: pip install datasets
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fiveaichess.dataset import check_sign, make_records, write_dataset  # noqa: E402

COLUMNS = ["fen", "cp", "mate", "depth"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bron", default="Lichess/chess-position-evaluations", help="naam van de dataset op Hugging Face")
    p.add_argument("--bestand", default=None, help="lokaal .parquet- of .jsonl-bestand in plaats van de bron")
    p.add_argument("--uit", default="data/dataset", help="map voor de CSV-bestanden")
    p.add_argument("--aantal", type=int, default=20000, help="stellingen per fase (middenspel en eindspel)")
    p.add_argument("--min-diepte", type=int, default=20, help="laagste diepte van de Stockfish-evaluatie")
    p.add_argument("--grens", type=float, default=0.35, help="fasewaarde: erboven middenspel, eronder eindspel")
    p.add_argument("--clip", type=int, default=1000, help="cp wordt hierop afgekapt (in centipion)")
    p.add_argument("--test-aandeel", type=float, default=0.1)
    p.add_argument("--max-rijen", type=int, default=5_000_000, help="stop na zoveel gelezen rijen")
    p.add_argument("--cp-van", choices=["wit", "aan-zet"], default=None,
                   help="vanuit wie `cp` is; controleer eerst met --controleer-teken")
    p.add_argument("--controleer-teken", action="store_true", help="bepaal het teken van cp en stop")
    args = p.parse_args(argv)
    if not args.controleer_teken and args.cp_van is None:
        p.error("geef --cp-van op (wit of aan-zet); controleer het eerst met --controleer-teken")
    return args


def open_rows(args):
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("Installeer eerst de bibliotheek 'datasets': pip install datasets")
    if args.bestand:
        kind = "parquet" if args.bestand.endswith(".parquet") else "json"
        ds = load_dataset(kind, data_files=args.bestand, split="train", streaming=True)
    else:
        ds = load_dataset(args.bron, split="train", streaming=True)
    if hasattr(ds, "select_columns"):
        ds = ds.select_columns(COLUMNS)  # de kolom 'line' is groot en niet nodig
    for i, row in enumerate(ds):
        if i >= args.max_rijen:
            return
        yield {k: row[k] for k in COLUMNS}


def main(argv=None) -> int:
    args = parse_args(argv)
    rows = open_rows(args)
    if args.controleer_teken:
        r = check_sign(rows)
        print(f"{r['rijen']} stellingen gelezen")
        print(f"correlatie van cp met het materiaalverschil vanuit wit: {r['corr_wit']:.3f}")
        print(f"correlatie van cp met het materiaalverschil vanuit de speler aan zet: {r['corr_aan_zet']:.3f}")
        print(f"Conclusie: cp is vanuit {r['cp_van']}. Gebruik --cp-van {r['cp_van']}")
        return 0
    stats: dict = {}
    result = write_dataset(make_records(rows, args.cp_van, args.min_diepte, args.grens, args.clip, stats),
                           args.uit, args.aantal, args.test_aandeel)
    for kind, s in result.items():
        print(f"{kind}: {s['rijen']} stellingen, gemiddelde cp {s['gem_cp']:.0f}, "
              f"aandeel met |cp| >= 300: {s['aandeel_groot']:.2f}")
    print("Weggelaten:", ", ".join(f"{k} {v}" for k, v in sorted(stats.items())) or "niets")
    print(f"Bestanden in {args.uit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
