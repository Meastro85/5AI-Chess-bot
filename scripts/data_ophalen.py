r"""Stap 1 van de datapipeline: de Lichess-evaluaties ophalen en schoonmaken (spec_datapipeline_300m).

    python scripts\data_ophalen.py --data-root C:\chessdata --max-bestanden 2

Leest per bronbestand alleen fen, cp, mate en depth, gooit mat en te ondiepe evaluaties weg, houdt per stelling de diepste en
schrijft naar <root>\schoon\bucket=NN\*.parquet. Bestanden die klaar zijn (manifest.json) worden overgeslagen: opnieuw
starten gaat verder, en een nieuw bronbestand voegt alleen nieuwe stellingen toe.
Nodig: pip install duckdb pyarrow tqdm huggingface_hub
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fiveaichess.data_io import data_root  # noqa: E402
from fiveaichess.pipeline import BUCKETS, schoon_maken  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=None, help=r"standaard %%CHESSDATA%% of C:\chessdata (buiten OneDrive)")
    p.add_argument("--bron", default="Lichess/chess-position-evaluations", help="dataset op Hugging Face")
    p.add_argument("--bestanden", nargs="*", default=None, help="lokale .parquet-bestanden in plaats van de bron")
    p.add_argument("--min-diepte", type=int, default=20)
    p.add_argument("--max-bestanden", type=int, default=None, help="alleen de eerste N bronbestanden (proefrun)")
    p.add_argument("--geheugen", default="10GB", help="geheugengrens van DuckDB")
    p.add_argument("--threads", type=int, default=None)
    args = p.parse_args(argv)
    if args.bestanden:
        bronnen = args.bestanden
    else:
        from huggingface_hub import HfApi
        namen = sorted(f for f in HfApi().list_repo_files(args.bron, repo_type="dataset") if f.endswith(".parquet"))
        bronnen = [f"hf://datasets/{args.bron}/{n}" for n in namen]
    r = schoon_maken(data_root(args.data_root), bronnen[:args.max_bestanden], args.min_diepte, BUCKETS, args.geheugen, args.threads)
    print(f"Bestanden in {data_root(args.data_root) / 'schoon'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
