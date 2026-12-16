"""Tabellen lezen, ongeacht het formaat: een .csv, een .parquet of een map met parquet-bestanden."""
import os
from pathlib import Path

import pyarrow.csv as pacsv
import pyarrow.dataset as pads

DEFAULT_ROOT = r"C:\chessdata"  # buiten OneDrive: die synchroniseert en vergrendelt grote bestanden


def data_root(arg: str | None = None) -> Path:
    return Path(arg or os.environ.get("CHESSDATA") or DEFAULT_ROOT)


def lees_tabel(pad, kolommen: list[str] | None = None):
    """pyarrow-tabel met (alleen) de gevraagde kolommen."""
    p = Path(pad)
    if p.suffix == ".csv":
        return pacsv.read_csv(p, convert_options=pacsv.ConvertOptions(include_columns=list(kolommen or [])))
    return pads.dataset(p, format="parquet", partitioning="hive" if p.is_dir() else None).to_table(columns=kolommen)
