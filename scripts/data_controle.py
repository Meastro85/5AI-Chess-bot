r"""Stap 3 van de datapipeline: lekt de split? (spec_datapipeline_300m)

    python scripts\data_controle.py --data-root C:\chessdata --kenmerken volledig

Neemt een steekproef van val- en teststellingen, speelt elke legale zet en zoekt de hash van het resultaat in train, en
andersom. Vroeger (ticket 12b) lag 68 % van de teststellingen binnen 2 velden van een trainstelling. Doel: duidelijk
lager, liefst onder 10 %. Het lek zit bij zetten die de pionnen of het materiaal veranderen (dan verandert de sleutel);
pipeline.MAX_VERPLAATST raakt alleen de openingsstellingen en lost dit niet op. De twee percentages meten twee richtingen
van hetzelfde soort paren: tel ze (in aantallen) bij elkaar op voor het lek in beide richtingen.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fiveaichess.data_io import data_root  # noqa: E402
from fiveaichess.pipeline import controle  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=None)
    p.add_argument("--kenmerken", choices=["volledig", "goedkoop"], default="volledig")
    p.add_argument("--steekproef", type=int, default=1_000_000)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--geheugen", default="10GB")
    args = p.parse_args(argv)
    r = controle(data_root(args.data_root), args.kenmerken, args.steekproef, args.workers, args.geheugen)
    print(f"rijen: {r['rijen']:,}  per deel: {r['per_deel']}")
    print(f"per stelling gesplitst (hooguit {2} pionnen verplaatst): {r['per_stelling_gesplitst']:.1%}")
    print(f"grootste splitsleutel: {r['grootste_splitsleutel']:.3%} van alle rijen")
    print(f"val/test-stellingen met een trainstelling een zet verder: {r['val_test_met_train_kind']:.1%} (steekproef {r['steekproef'][0]:,})")
    print(f"trainstellingen met een val/test-stelling een zet verder: {r['train_met_val_test_kind']:.1%} (steekproef {r['steekproef'][1]:,})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
