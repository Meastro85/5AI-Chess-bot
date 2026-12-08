"""Dataset voor het middenspelnetwerk (ticket 13), zoals HousesDataset in het deep learning-lab."""
import csv
from pathlib import Path

import chess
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
    """fen -> stabiliteitsdiepte uit scripts/label_diepte.py; een ontbrekend bestand betekent: geen diepte-labels."""
    if not Path(path).is_file():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["fen"]: min(float(r["diepte_nodig"]), MAX_DEPTH) for r in csv.DictReader(f)}


class MiddlegameBoardDataset(Dataset):
    """Zoals MiddlegameDataset, maar met het bord erbij voor het cnn.

    `data` = (borden, kenmerken, gespiegelde borden) en `targets` = (cp_wit, diepte). De diepte is standaard de kolom
    `diepte` uit het csv-bestand zelf (begrensd op 50): dat is de diepte waarop Stockfish de stelling beoordeelde.
    Met `depth_path` (scripts/label_diepte.py) komt de stabiliteitsdiepte in de plaats; een stelling zonder label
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
