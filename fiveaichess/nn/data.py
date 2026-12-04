"""Dataset voor het middenspelnetwerk (ticket 13), zoals HousesDataset in het deep learning-lab."""
import csv

import torch
from torch.utils.data import Dataset

from fiveaichess.heuristics import config as cfg

FEATURES = tuple(cfg.MG_WEIGHTS) + ("tempo",)  # 22 kenmerken (wit min zwart) + tempo (+1 wit aan zet, -1 zwart)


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
