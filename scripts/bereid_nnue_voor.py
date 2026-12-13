"""Data voor de NNUE klaarmaken (spec 10, stap 2): de vier CSV's van ticket 12 samenvoegen, kenmerken opnieuw
uitrekenen vanuit de FEN, filteren, groeperen per pseudo-partij, splitsen 80/10/10 en eindspelrijen in train herhalen.

    python scripts\\bereid_nnue_voor.py --in data\\dataset_raw_2m --uit data\\dataset\\nnue_klaar.csv

Nodig: pip install numpy. Duurt ongeveer 20 minuten voor 2,8 miljoen rijen.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fiveaichess.training_data import NNUE_MAX_GROUP, prepare_nnue  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="in_dir", default="data/dataset_raw_2m",
                   help="map met middenspel_train/_test.csv en eindspel_train/_test.csv")
    p.add_argument("--uit", default="data/dataset/nnue_klaar.csv")
    p.add_argument("--max-verschil", type=int, default=4, help="velden verschil om in dezelfde groep te komen")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--kenmerken", choices=["volledig", "goedkoop"], default="volledig",
                   help="volledig: 23 middenspelkenmerken + eindspelmobiliteit (spec 11); goedkoop: de 15 + 9 van spec 10")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="processen voor de kenmerken")
    args = p.parse_args(argv)
    r = prepare_nnue(args.in_dir, args.uit, args.max_verschil, args.seed, args.kenmerken, args.workers)
    t = r["tellingen"]
    print(f"gelezen: {t['gelezen']}")
    for reason in ("niet_rustig", "kale_koning"):
        print(f"  weg ({reason}): {t.get(reason, 0)}")
    print(f"over: {r['over']}  per deel: {r['per_deel']}")
    print(f"groepen: {r['groepen']}, grootste groep: {r['grootste_groep']} ({r['grootste_groep'] / r['over']:.1%})")
    print(f"per stelling gesplitst (groepen boven {NNUE_MAX_GROUP:.0%}): {r['opgesplitst']} rijen ({r['opgesplitst'] / r['over']:.1%})")
    print(f"eindspelrijen herhaald in train: {r['eindspel_herhaald']}, aandeel p > 0,5 in train: {r['eindspel_aandeel_train']:.1%}")
    print(f"Bestand: {args.uit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
