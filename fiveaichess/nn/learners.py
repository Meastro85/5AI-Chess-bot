"""Learner voor de evaluatie (ticket 13), gebaseerd op RegressionLearner uit het deep learning-lab.

Verschillen met het lab: het verlies is MSE in winstkans, de leader wordt gekozen op het validatieverlies,
er is een optioneel L2-anker naar de beginwaarden en early stopping.
"""
import os
import math
import time

import torch
from torch.nn import Module
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Dataset

MAX_DEPTH = 50  # de diepte-uitvoer (als het model die heeft) gaat van 0 tot 50


class EvalRegressionLearner:

    def __init__(self, model: Module, criterion: Module, optimizer: Optimizer, K: float = 400.0,
                 anchor_lambda: float = 0.0, w0: torch.Tensor | None = None, folder: str = "checkpoints/middenspel",
                 depth_lambda: float = 0.1):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.K = K  # cp naar winstkans: sigmoid(cp / K)
        self.anchor_lambda = anchor_lambda
        self.w0 = None if w0 is None else w0.detach().clone()  # beginwaarden in de genormaliseerde schaal
        self.folder = folder
        self.depth_lambda = depth_lambda  # gewicht van de diepte in het verlies (alleen modellen met twee uitvoeren)

    def save(self, label):
        os.makedirs(self.folder, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(self.folder, self.model.__class__.__name__ + "_" + label))

    def load(self, label):
        self.model.load_state_dict(
            torch.load(os.path.join(self.folder, self.model.__class__.__name__ + "_" + label), weights_only=True))

    @staticmethod
    def _to(data, device):
        """Een model met meer invoeren (cnn: bord, kenmerken, gespiegeld bord) krijgt een tuple of lijst."""
        return [d.to(device) for d in data] if isinstance(data, (list, tuple)) else data.to(device)

    @staticmethod
    def _call(model, data):
        return model(*data) if isinstance(data, (list, tuple)) else model(data)

    def _loss(self, predictions, targets):
        """Verlies in winstkans op de cp; met twee uitvoeren (cp, diepte) komt er een SmoothL1 op de diepte bij."""
        cp = self.criterion(torch.sigmoid(predictions[:, :1] / self.K), torch.sigmoid(targets[:, :1] / self.K))
        if predictions.shape[1] < 2:
            return cp
        known = ~torch.isnan(targets[:, 1])  # stellingen zonder diepte-label tellen alleen voor de cp
        if not known.any():
            return cp
        depth = torch.nn.functional.smooth_l1_loss(predictions[known, 1] / MAX_DEPTH, targets[known, 1] / MAX_DEPTH)
        return cp + self.depth_lambda * depth

    def train(self, train_dataloader: DataLoader, valid_dataloader: DataLoader, epochs: int, device: torch.device,
              patience: int = 10, verbose: bool = True, scheduler=None):
        """`scheduler`: optioneel, bv. ReduceLROnPlateau; krijgt na elke epoch het validatieverlies."""

        self.model.to(device)
        w0 = None if self.w0 is None else self.w0.to(device)
        train_losses, valid_losses = [], []

        for epoch in range(epochs):

            t0 = time.time()
            self.model.train()
            train_loss = 0

            for data, targets in train_dataloader:
                data, targets = self._to(data, device), targets.to(device)

                self.optimizer.zero_grad()
                loss = self._loss(self._call(self.model, data), targets)
                if self.anchor_lambda and w0 is not None:  # L2-anker: zeldzame kenmerken blijven bij de beginwaarde
                    loss = loss + self.anchor_lambda * ((self.model.linear_layer.weight - w0) ** 2).sum()
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item() * len(targets)

            train_losses.append(train_loss / len(train_dataloader.dataset))
            valid_losses.append(self._evaluate(valid_dataloader, device))
            lr = self.optimizer.param_groups[0]["lr"]  # de leersnelheid van deze epoch
            if scheduler is not None:
                scheduler.step(valid_losses[-1])
            if verbose:
                    print(f"train epoch [{epoch + 1}/{epochs}]:\ttrain loss = {train_losses[-1]:.6f}"
                      f"\tvalid loss = {valid_losses[-1]:.6f}\t{time.time() - t0:.0f} s"
                      + (f"\tlr = {lr:.0e}" if scheduler is not None else ""), flush=True)

            if valid_losses[-1] <= min(valid_losses):
                self.save("leader")
            elif epoch - valid_losses.index(min(valid_losses)) >= patience:
                if verbose:
                    print(f"early stopping: {patience} epochs zonder beter validatieverlies")
                break

        self.save("final")
        return train_losses, valid_losses

    @torch.no_grad()
    def _evaluate(self, dataloader, device):
        self.model.eval()
        total = 0.0
        for data, targets in dataloader:
            data, targets = self._to(data, device), targets.to(device)
            total += self._loss(self._call(self.model, data), targets).item() * len(targets)
        return total / len(dataloader.dataset)

    @torch.no_grad()
    def test(self, dataset: Dataset, device: torch.device) -> dict:
        """Verlies in winstkans, RMSE in centipion en correlatie met cp_wit; met een diepte-uitvoer ook de gemiddelde afwijking in plies."""
        self.model.to(device)
        self.model.eval()
        data, targets = dataset.data, dataset.targets.to(device)
        parts = data if isinstance(data, tuple) else (data,)
        predictions = torch.cat([self._call(self.model, self._to(self._chunk(parts, i), device))
                                 for i in range(0, len(targets), 2048)])
        pair = torch.stack([predictions[:, 0], targets[:, 0]])
        result = {"verlies": self._loss(predictions, targets).item(),
                  "rmse_cp": math.sqrt(torch.mean((predictions[:, 0] - targets[:, 0]) ** 2).item()),
                  "correlatie": torch.corrcoef(pair)[0, 1].item()}
        if predictions.shape[1] > 1 and not torch.isnan(targets[:, 1]).all():
            known = ~torch.isnan(targets[:, 1])
            result["diepte_mae"] = (predictions[known, 1] - targets[known, 1]).abs().mean().item()
        return result

    @staticmethod
    def _chunk(parts, start, size=2048):
        """Een stuk van alle invoeren; één invoer blijft een tensor, meer invoeren een lijst (uint8-borden worden float)."""
        chunk = [p[start:start + size].float() for p in parts]
        return chunk if len(chunk) > 1 else chunk[0]


class Batches:
    """Batches rechtstreeks uit `dataset.data` en `dataset.targets`, in plaats van een DataLoader die elke stelling
    apart ophaalt en samenplakt. Zelfde gebruik: `for data, targets in Batches(...)` en `.dataset`."""

    def __init__(self, dataset: Dataset, batch_size: int, shuffle: bool = False):
        self.dataset, self.batch_size, self.shuffle = dataset, batch_size, shuffle

    def __len__(self):
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        n = len(self.dataset)
        order = torch.randperm(n) if self.shuffle else torch.arange(n)  # randperm volgt torch.manual_seed
        data = self.dataset.data
        parts = data if isinstance(data, tuple) else (data,)
        for start in range(0, n, self.batch_size):
            idx = order[start:start + self.batch_size]
            chunk = [p[idx].float() for p in parts]  # uint8-borden worden hier pas float
            yield (chunk if len(chunk) > 1 else chunk[0]), self.dataset.targets[idx]
