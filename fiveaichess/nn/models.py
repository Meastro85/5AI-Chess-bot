"""Modellen voor het middenspel (ticket 13), zoals models.py in het deep learning-lab."""
import json
from datetime import datetime
from pathlib import Path

import torch

from fiveaichess.nn.data import FEATURES


class LinearEvalModel(torch.nn.Module):
    """Fase 1: eval = w · features, in centipion vanuit wit. Dezelfde formule als evaluate_middlegame.

    De kenmerken worden gedeeld door hun standaardafwijking (`scale`), zodat ze op een vergelijkbare schaal leren.
    Geen bias: wit min zwart moet bij een gespiegelde stelling exact het tegengestelde geven.
    """

    def __init__(self, scale: torch.Tensor, init_weights_cp: torch.Tensor):
        super().__init__()
        self.register_buffer("scale", scale.clone())                   # (23,)
        self.linear_layer = torch.nn.Linear(len(FEATURES), 1, bias=False)
        with torch.no_grad():
            self.linear_layer.weight[:] = init_weights_cp * scale      # start exact bij de huidige gewichten

    def forward(self, x: torch.Tensor):
        return self.linear_layer(x / self.scale)                       # (B, 23) -> (B, 1)

    def freeze(self, names) -> None:
        """Deze kenmerken leren niet mee. Vast materiaal houdt de schaal (pion = 100 cp) gelijk aan de eindspel-evaluatie."""
        mask = torch.tensor([[0.0 if k in names else 1.0 for k in FEATURES]])
        self.linear_layer.weight.register_hook(lambda grad: grad * mask)

    def weights_cp(self) -> torch.Tensor:
        """Terug naar centipion: dit zijn de getallen voor MG_WEIGHTS en MG_TEMPO."""
        return self.linear_layer.weight.detach()[0] / self.scale


def save_weights_json(weights_cp: torch.Tensor, folder, meta: dict) -> Path:
    """Schrijf mg_weights_v<n>.json met het eerstvolgende vrije nummer; een bestaand bestand wordt nooit overschreven."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while (folder / f"mg_weights_v{n}.json").exists():
        n += 1
    path = folder / f"mg_weights_v{n}.json"
    weights = {k: round(float(w), 2) for k, w in zip(FEATURES, weights_cp)}
    data = {"gewichten": weights, "meta": {"datum": datetime.now().isoformat(timespec="seconds"), **meta}}
    with open(path, "x", encoding="utf-8") as f:  # "x": faalt als het bestand toch al bestaat
        json.dump(data, f, indent=2)
    return path
