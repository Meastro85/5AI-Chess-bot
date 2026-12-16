r"""Stap 2 van de datapipeline: kenmerken, NNUE-indices, hash en deel (train/val/test) per stelling (spec_datapipeline_300m).

    python scripts\data_kenmerken.py --data-root C:\chessdata --kenmerken volledig --cp-van wit --workers 11

Dit is de dure stap: eerst `--max-shards 5` om het tempo te meten. Een shard waarvan het uitvoerbestand bestaat wordt
overgeslagen, dus na een onderbreking verlies je hoogstens de shards die op dat moment bezig waren.
cp-van: vanuit wie `cp` in de bron staat; controleer eerst met scripts\maak_dataset.py --controleer-teken.
Nodig: pip install duckdb pyarrow tqdm numpy
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fiveaichess.data_io import data_root  # noqa: E402
from fiveaichess.pipeline import kenmerken_maken  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=None)
    p.add_argument("--kenmerken", choices=["volledig", "goedkoop"], default="volledig")
    p.add_argument("--cp-van", choices=["wit", "aan-zet"], required=True)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--clip", type=int, default=1000)
    p.add_argument("--max-shards", type=int, default=None)
    args = p.parse_args(argv)
    kenmerken_maken(data_root(args.data_root), args.kenmerken, args.cp_van, args.workers, args.clip, args.max_shards)
    return 0


if __name__ == "__main__":
    sys.exit(main())
