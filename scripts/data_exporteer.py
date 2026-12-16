r"""Stap 4 van de datapipeline: kenmerken naar het trainingsformaat (numpy-memmap) (spec_datapipeline_300m).

    python scripts\data_exporteer.py --data-root C:\chessdata --kenmerken volledig --versie v1
    python scripts\data_exporteer.py --bron C:\chessdata\kenmerken\volledig_oud --kenmerken volledig --versie oud   (oude csv, na zet_csv_om.py)

Uitvoer: <root>\training\<set>\<versie>\{train,val,test}\*.npy en meta.json. Daarna trainen met
    python scripts\train_nnue.py --stap nnue --data C:\chessdata\training\volledig\v1 ...
--filter middenspel: alleen rijen voor de middenspelnetwerken van ticket 13 (geen blendzone, geen opening).
--max-val en --max-test kappen val en test af (0 = alles): 3 M rijen volstaat en elke epoch meet val opnieuw.
Nodig: pip install pyarrow tqdm numpy
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fiveaichess.data_io import data_root  # noqa: E402
from fiveaichess.pipeline import exporteer  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=None)
    p.add_argument("--kenmerken", choices=["volledig", "goedkoop"], default="volledig")
    p.add_argument("--bron", default=None, help=r"map met kenmerken-parquet (standaard <root>\kenmerken\<kenmerken>)")
    p.add_argument("--versie", required=True)
    p.add_argument("--filter", choices=["middenspel"], default=None)
    p.add_argument("--max-val", type=int, default=3_000_000)
    p.add_argument("--max-test", type=int, default=3_000_000)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)
    root = data_root(args.data_root)
    uit = root / "training" / args.kenmerken / args.versie
    meta = exporteer(args.bron or root / "kenmerken" / args.kenmerken, uit, args.kenmerken, args.filter, args.seed,
                     args.max_val, args.max_test, root / "logs" / "pipeline_log.csv")
    print(f"rijen: {meta['rijen']}, eindspelgewicht in train: x{meta['eg_factor']:.2f}\nBestanden in {uit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
