"""Dataset voor het middenspelnetwerk (ticket 13), zoals HousesDataset in het deep learning-lab."""
import copy
import csv
import json
import warnings
from pathlib import Path

import chess
import numpy as np
import torch
from torch.utils.data import Dataset

from fiveaichess.heuristics import config as cfg

FEATURES = tuple(cfg.MG_WEIGHTS) + ("tempo",)  # 22 kenmerken (wit min zwart) + tempo (+1 wit aan zet, -1 zwart)


def config_weights() -> torch.Tensor:
    """De beginwaarden in config.py (v0), ook als de bot nu gewichten uit een bestand gebruikt: de start van een eerste run."""
    weights, tempo = cfg.MG_DEFAULT
    return torch.tensor([weights[k] for k in weights] + [tempo], dtype=torch.float32)


def initial_weights() -> torch.Tensor:
    """De gewichten die de bot nu gebruikt (MG_WEIGHTS + MG_TEMPO), in cp: het startpunt en het anker."""
    return torch.tensor([cfg.MG_WEIGHTS[k] for k in cfg.MG_WEIGHTS] + [cfg.MG_TEMPO], dtype=torch.float32)


class MiddlegameDataset(Dataset):
    """Rijen van `middenspel_klaar.csv` (ticket 12b) met `deel` == part. Alles vanuit wit, net als cp_wit."""

    def __init__(self, path, part: str):
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["deel"] == part]
        if not rows:
            raise ValueError(f"{path}: geen rijen met deel '{part}'")
        self.data = torch.tensor([[float(r[k]) for k in FEATURES] for r in rows])  # (n, 23)
        self.targets = torch.tensor([[float(r["cp_wit"])] for r in rows])            # (n, 1)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


MAX_DEPTH = 50  # nooit dieper: de diepte-uitvoer van het cnn gaat van 0 tot 50
PIECES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)


def encode_board(board: chess.Board) -> torch.Tensor:
    """(17, 8, 8): vlak 0-5 witte stukken, 6-11 zwarte, 12 wit aan zet, 13-16 rokaderechten (wit kort/lang, zwart kort/lang)."""
    planes = torch.zeros(17, 8, 8, dtype=torch.uint8)
    for sq, piece in board.piece_map().items():
        planes[PIECES.index(piece.piece_type) + (0 if piece.color == chess.WHITE else 6), chess.square_rank(sq), chess.square_file(sq)] = 1
    planes[12] = int(board.turn == chess.WHITE)
    for i, (color, kingside) in enumerate(((chess.WHITE, True), (chess.WHITE, False), (chess.BLACK, True), (chess.BLACK, False))):
        planes[13 + i] = int(board.has_kingside_castling_rights(color) if kingside else board.has_queenside_castling_rights(color))
    return planes


def load_depth_labels(path) -> dict[str, float]:
    """fen -> stabiliteitsdiepte uit scripts/data/label_diepte.py; een ontbrekend bestand betekent: geen diepte-labels."""
    if not Path(path).is_file():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["fen"]: min(float(r["diepte_nodig"]), MAX_DEPTH) for r in csv.DictReader(f)}


class MiddlegameBoardDataset(Dataset):
    """Zoals MiddlegameDataset, maar met het bord erbij voor het cnn.

    `data` = (borden, kenmerken, gespiegelde borden) en `targets` = (cp_wit, diepte). De diepte is standaard de kolom
    `diepte` uit het csv-bestand zelf (begrensd op 50): dat is de diepte waarop Stockfish de stelling beoordeelde.
    Met `depth_path` (scripts/data/label_diepte.py) komt de stabiliteitsdiepte in de plaats; een stelling zonder label
    heeft dan diepte NaN en telt alleen mee voor de cp. Het gespiegelde bord (kleuren gewisseld) geeft de symmetrie.
    """

    def __init__(self, path, part: str, depth_path=None):
        cache = Path(path).with_suffix(f".{part}.pt")  # de gecodeerde borden, naast het csv-bestand
        if depth_path is None and cache.is_file() and cache.stat().st_mtime >= Path(path).stat().st_mtime:
            saved = torch.load(cache, weights_only=True)
            self.data, self.targets = tuple(saved["data"]), saved["targets"]
            return
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["deel"] == part]
        if not rows:
            raise ValueError(f"{path}: geen rijen met deel '{part}'")
        labels = load_depth_labels(depth_path) if depth_path else None
        boards = [chess.Board(r["fen"]) for r in rows]
        self.data = (torch.stack([encode_board(b) for b in boards]),                                   # (N, 17, 8, 8) uint8
                     torch.tensor([[float(r[k]) for k in FEATURES] for r in rows]),                    # (N, 23)
                     torch.stack([encode_board(b.mirror()) for b in boards]))                          # (N, 17, 8, 8)
        self.targets = torch.tensor([[float(r["cp_wit"]), min(float(r["diepte"]), MAX_DEPTH) if labels is None else labels.get(r["fen"], float("nan"))]
                                 for r in rows])  # (N, 2)
        if depth_path is None:  # shortcut: met eigen diepte-labels geen cache, die hangt dan ook van dat bestand af
            torch.save({"data": list(self.data), "targets": self.targets}, cache)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        board, features, mirrored = self.data
        return (board[idx].float(), features[idx], mirrored[idx].float()), self.targets[idx]


class NnueDataset(Dataset):
    """Rijen van `nnue_klaar.csv` (spec 10) met `deel` == part, vanuit de speler aan zet.

    `data` = (mg (n, 16), eg (n, 10), extra (n, 4) = p, schaal, mopup, onvoldoende, zet (n, 32), ander (n, 32)) en
    `targets` = cp_zet (n, 1). De koningsschaal zit al in de koningskolommen van mg, zoals in `_weighted`:
    lin_mg = w . (s * f). zet en ander zijn de NNUE-inputs uit de FEN (int16, aangevuld met PAD tot 32).
    Na de eerste keer staat alles in `<csv>.<deel>.pt` naast het csv-bestand.
    Spec 11: de kolommen (`mg_names`, `eg_names`) komen uit de kop van de csv, dus elke kenmerkset werkt.
    """

    def __init__(self, path, part: str):
        with open(path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f))
        self.mg_names = tuple(c for c in header if c.startswith("mg_"))
        self.eg_names = tuple(c for c in header if c.startswith("eg_"))
        cache = Path(path).with_suffix(f".{part}.pt")
        if cache.is_file() and cache.stat().st_mtime >= Path(path).stat().st_mtime:
            saved = torch.load(cache, weights_only=True)
            self.data, self.targets = tuple(saved["data"]), saved["targets"]
            return
        import numpy as np
        from array import array
        from fiveaichess.heuristics.nnue import PAD, indices
        NNUE_MG, NNUE_EG = self.mg_names, self.eg_names
        king = [k[3:] in cfg.MG_KING_KEYS for k in NNUE_MG]  # tempo is geen koningskenmerk
        mg, eg, extra, cp = array("f"), array("f"), array("f"), array("f")  # 4 bytes per getal, geen python-lijsten
        zet, ander = array("h"), array("h")
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["deel"] != part:
                    continue
                s = float(r["koningsschaal"])
                mg.extend(float(r[k]) * (s if is_king else 1.0) for k, is_king in zip(NNUE_MG, king))
                eg.extend(float(r[k]) for k in NNUE_EG)
                extra.extend(float(r[k]) for k in ("p", "schaal", "mopup", "onvoldoende"))
                cp.append(float(r["cp_zet"]))
                for out, idx in zip((zet, ander), indices(chess.Board(r["fen"]))):
                    out.extend(idx + [PAD] * (32 - len(idx)))
        if not cp:
            raise ValueError(f"{path}: geen rijen met deel '{part}'")
        t = lambda a, n, dt: torch.from_numpy(np.frombuffer(a, dtype=dt).reshape(-1, n).copy())  # noqa: E731
        self.data = (t(mg, len(NNUE_MG), np.float32), t(eg, len(NNUE_EG), np.float32), t(extra, 4, np.float32),
                     t(zet, 32, np.int16), t(ander, 32, np.int16))
        self.targets = t(cp, 1, np.float32)
        torch.save({"data": list(self.data), "targets": self.targets}, cache)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return tuple(d[idx] for d in self.data), self.targets[idx]


class NnueMemmapDataset(Dataset):
    """Zoals NnueDataset, maar uit de map van `scripts/data/data_exporteer.py` (spec_datapipeline_300m): `.npy`-bestanden die
    het besturingssysteem per blok inleest, dus zonder laadtijd en zonder RAM voor de hele set. `weights` (alleen train)
    zijn de gewichten van de eindspelrijen; `Batches` herhaalt zo'n rij gemiddeld `gewicht` keer per epoch."""

    block = 65536  # `Batches` leest en schudt in blokken van zoveel rijen: losse rijen uit 60 GB zijn te traag

    def __init__(self, path, part: str):
        meta = json.loads((Path(path) / "meta.json").read_text(encoding="utf-8"))
        if not meta["rijen"][part]:
            raise ValueError(f"{path}: geen rijen met deel '{part}'")
        folder = Path(path) / part
        self._bron = {}  # naam -> (pad, dtype, vorm, offset): `lees_rijen` leest daarmee rechtstreeks uit het bestand

        def load(name):  # "r": alleen lezen. Windows rekent een schrijfbare ("c") mapping van 30+ GB volledig mee als geheugen
            with warnings.catch_warnings():  # (WinError 1450); torch waarschuwt dat de array niet schrijfbaar is, wij schrijven er nooit in
                warnings.simplefilter("ignore")
                mm = np.load(folder / f"{name}.npy", mmap_mode="r")
                self._bron[name] = (folder / f"{name}.npy", mm.dtype, mm.shape, mm.offset)
                return torch.from_numpy(mm)
        self.mg_names, self.eg_names = tuple(meta["mg"]), tuple(meta["eg"])
        self.data = tuple(load(n) for n in ("mg", "eg", "extra", "zet", "ander"))
        self.targets = load("cp").float().unsqueeze(1)
        self.weights = load("gewicht") if (folder / "gewicht.npy").is_file() else None

    def lees_rijen(self, a: int, b: int) -> list:
        """Rijen a tot b van mg, eg, extra, zet en ander met gewone bestandsleesacties (één aaneengesloten stuk per array).
        Een memmap die 38 GB aflopen blijft in het werkgeheugen van het proces staan en laat Windows vastlopen op RAM en
        schijf; gelezen bestandsdata komt in de gewone bestandscache, die het systeem zelf weer vrijgeeft."""
        uit = []
        for naam in ("mg", "eg", "extra", "zet", "ander"):
            pad, dtype, vorm, offset = self._bron[naam]
            rij = int(np.prod(vorm[1:], dtype=np.int64))
            arr = np.fromfile(pad, dtype=dtype, count=(b - a) * rij, offset=offset + a * rij * dtype.itemsize)
            uit.append(torch.from_numpy(arr.reshape((b - a,) + tuple(vorm[1:]))))
        return uit

    def head(self, n: int):
        """De eerste n rijen (de rijen zijn geschud, dus een steekproef): voor schalen en tussentijdse metingen."""
        new = copy.copy(self)
        new.data, new.targets = tuple(d[:n] for d in self.data), self.targets[:n]
        new.weights = None if self.weights is None else self.weights[:n]
        return new

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return tuple(d[idx] for d in self.data), self.targets[idx]


def open_nnue(path, part: str):
    """Een map van de nieuwe pipeline of een `nnue_klaar.csv`."""
    return NnueMemmapDataset(path, part) if Path(path).is_dir() else NnueDataset(path, part)


def val_middenspel(path) -> list[tuple[str, float]]:
    """(fen, cp_zet) van de val-stellingen met p = 0, uit een memmap-map (voor de vergelijking met de oude modellen)."""
    folder = Path(path) / "val"
    fens = (folder / "fen.txt").read_text(encoding="utf-8").splitlines()
    p, cp = np.load(folder / "extra.npy", mmap_mode="r")[:, 0], np.load(folder / "cp.npy", mmap_mode="r")
    return [(fen, float(c)) for fen, pp, c in zip(fens, p, cp) if pp == 0.0]
