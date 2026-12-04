"""Learner voor de evaluatie (ticket 13), gebaseerd op RegressionLearner uit het deep learning-lab.

Verschillen met het lab: het verlies is MSE in winstkans, de leader wordt gekozen op het validatieverlies,
er is een optioneel L2-anker naar de beginwaarden en early stopping.
"""
import os
import math

import torch
from torch.nn import Module
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Dataset


class EvalRegressionLearner:

    def __init__(self, model: Module, criterion: Module, optimizer: Optimizer, K: float = 400.0,
                 anchor_lambda: float = 0.0, w0: torch.Tensor | None = None, folder: str = "checkpoints/middenspel"):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.K = K  # cp naar winstkans: sigmoid(cp / K)
        self.anchor_lambda = anchor_lambda
        self.w0 = None if w0 is None else w0.detach().clone()  # beginwaarden in de genormaliseerde schaal
        self.folder = folder

    def save(self, label):
        os.makedirs(self.folder, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(self.folder, self.model.__class__.__name__ + "_" + label))

    def load(self, label):
        self.model.load_state_dict(
            torch.load(os.path.join(self.folder, self.model.__class__.__name__ + "_" + label), weights_only=True))

    def _loss(self, predictions, targets):
        return self.criterion(torch.sigmoid(predictions / self.K), torch.sigmoid(targets / self.K))

    def train(self, train_dataloader: DataLoader, valid_dataloader: DataLoader, epochs: int, device: torch.device,
              patience: int = 10, verbose: bool = True):

        self.model.to(device)
        w0 = None if self.w0 is None else self.w0.to(device)
        train_losses, valid_losses = [], []

        for epoch in range(epochs):

            self.model.train()
            train_loss = 0

            for data, targets in train_dataloader:
                data, targets = data.to(device), targets.to(device)

                self.optimizer.zero_grad()
                loss = self._loss(self.model(data), targets)
                if self.anchor_lambda and w0 is not None:  # L2-anker: zeldzame kenmerken blijven bij de beginwaarde
                    loss = loss + self.anchor_lambda * ((self.model.linear_layer.weight - w0) ** 2).sum()
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item() * len(data)

            train_losses.append(train_loss / len(train_dataloader.dataset))
            valid_losses.append(self._evaluate(valid_dataloader, device))
            if verbose:
                    print(f"train epoch [{epoch + 1}/{epochs}]:\ttrain loss = {train_losses[-1]:.6f}"
                      f"\tvalid loss = {valid_losses[-1]:.6f}")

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
            data, targets = data.to(device), targets.to(device)
            total += self._loss(self.model(data), targets).item() * len(data)
        return total / len(dataloader.dataset)

    @torch.no_grad()
    def test(self, dataset: Dataset, device: torch.device) -> dict:
        """Verlies in winstkans, RMSE in centipion en correlatie met cp_wit."""
        self.model.to(device)
        self.model.eval()
        data, targets = dataset.data.to(device), dataset.targets.to(device)
        predictions = self.model(data)
        pair = torch.stack([predictions[:, 0], targets[:, 0]])
        return {"verlies": self._loss(predictions, targets).item(),
                "rmse_cp": math.sqrt(torch.mean((predictions - targets) ** 2).item()),
                "correlatie": torch.corrcoef(pair)[0, 1].item()}
