"""Middenspel-data klaarmaken voor het netwerk (ticket 12b): filteren, groeperen per pseudo-partij, splitsen.

    python scripts\\bereid_training_voor.py --in data\\dataset --uit data\\dataset\\middenspel_klaar.csv

Nodig: pip install numpy
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fiveaichess.training_data import prepare  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="in_dir", default="data/dataset", help="map met middenspel_train.csv en _test.csv")
    p.add_argument("--uit", default="data/dataset/middenspel_klaar.csv")
    p.add_argument("--max-verschil", type=int, default=4, help="velden verschil om in dezelfde groep te komen")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)
    r = prepare(args.in_dir, args.uit, args.max_verschil, args.seed)
    t = r["tellingen"]
    print(f"gelezen: {t['gelezen']}")
    for reason in ("blendzone", "opening", "niet_rustig"):
        print(f"  weg ({reason}): {t.get(reason, 0)}")
    print(f"over: {r['over']}  per deel: {r['per_deel']}")
    print(f"groepen: {r['groepen']}, grootste groep: {r['grootste_groep']} "
          f"({r['grootste_groep'] / r['over']:.1%}; boven ~5% --max-verschil verlagen)")
    print(f"teststellingen met een trainstelling binnen 2 velden: {r['lek_test_binnen_2']:.1%}")
    print(f"Bestand: {args.uit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
