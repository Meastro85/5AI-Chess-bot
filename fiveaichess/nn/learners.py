"""Learner voor de evaluatie (ticket 13), gebaseerd op RegressionLearner uit het deep learning-lab.

Verschillen met het lab: het verlies is MSE in winstkans, de leader wordt gekozen op het validatieverlies,
er is een optioneel L2-anker naar de beginwaarden en early stopping.
"""
import os
import math
import queue
import threading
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
        if isinstance(train_dataloader, Batches):
            train_dataloader.device = device if torch.device(device).type != "cpu" else None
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

                train_loss = train_loss + loss.detach() * len(targets)  # geen .item() per batch: dat laat de GPU telkens wachten

            train_losses.append(float(train_loss) / len(train_dataloader.dataset))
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
        self.device = None  # `train` zet hier de GPU: een memmap-buffer gaat dan als geheel (fp16) naar de GPU en wordt daar gesneden

    def __len__(self):
        return math.ceil(len(self.dataset) / self.batch_size)

    def _buffers(self, starts, seed: int, buffer_blocks: int = 8):
        """Voor een memmap-dataset: per buffer 8 blokken die elk als één aaneengesloten stuk van schijf naar RAM gaan
        (sequentieel lezen, dus snel), daarna worden de rijen in RAM geschud. Een rij met `weights` komt gemiddeld
        `gewicht` keer voor (afgerond met kans). Levert (invoeren, doelen, volgorde) met rijnummers binnen de buffer."""
        ds, n = self.dataset, len(self.dataset)
        parts = ds.data if isinstance(ds.data, tuple) else (ds.data,)
        gen = torch.Generator().manual_seed(seed)  # eigen generator: de thread raakt de globale seed niet aan
        for i in range(0, len(starts), buffer_blocks):
            spans = [(s, min(s + ds.block, n)) for s in starts[i:i + buffer_blocks].tolist()]
            take = lambda t: torch.cat([t[a:b] for a, b in spans])  # noqa: E731  cat kopieert naar gewoon RAM
            if hasattr(ds, "lees_rijen"):  # gewone leesacties i.p.v. een memmap door te lopen (zie `lees_rijen`)
                gelezen = [ds.lees_rijen(a, b) for a, b in spans]
                local = [torch.cat([g[k] for g in gelezen]) for k in range(len(parts))]
            else:
                local = [take(p) for p in parts]
            targets = take(ds.targets)
            idx = torch.arange(len(targets))
            if ds.weights is not None:
                w = take(ds.weights).float()
                idx = idx.repeat_interleave(w.floor().long() + (torch.rand(len(idx), generator=gen) < w - w.floor()).long())
            order = idx[torch.randperm(len(idx), generator=gen)]
            if self.device is not None:  # snijden en naar float32 omzetten doet dan de GPU i.p.v. de CPU
                local, targets, order = [t.to(self.device) for t in local], targets.to(self.device), order.to(self.device)
            yield local, targets, order

    @staticmethod
    def _vooruit(bron, diepte: int = 1):
        """Leest de volgende buffer in een thread terwijl de huidige getraind wordt (torch geeft de GIL vrij bij kopiëren).
        RAM: hoogstens `diepte` + 2 buffers (~100 MB elk)."""
        wachtrij, stop, EINDE = queue.Queue(maxsize=diepte), threading.Event(), object()

        def zet(item):
            while not stop.is_set():
                try:
                    return wachtrij.put(item, timeout=0.5)
                except queue.Full:
                    pass

        def werk():
            try:
                for item in bron:
                    if stop.is_set():
                        return
                    zet(item)
                zet(EINDE)
            except BaseException as fout:  # noqa: BLE001  de fout wordt in de trainlus opnieuw opgegooid
                zet(fout)

        threading.Thread(target=werk, daemon=True).start()
        try:
            while (item := wachtrij.get()) is not EINDE:
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()

    def __iter__(self):
        ds, n = self.dataset, len(self.dataset)
        data = ds.data
        parts = data if isinstance(data, tuple) else (data,)
        if self.shuffle and getattr(ds, "block", 0):
            starts = torch.randperm(math.ceil(n / ds.block)) * ds.block  # volgt torch.manual_seed
            seed = int(torch.randint(2 ** 31 - 1, (1,)))
            buffers = self._vooruit(self._buffers(starts, seed))
        else:
            order = torch.randperm(n) if self.shuffle else torch.arange(n)
            buffers = [(parts, ds.targets, order)]
        for local, targets, order in buffers:
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                chunk = [p[idx].float() for p in local]  # uint8-borden worden hier pas float
                yield (chunk if len(chunk) > 1 else chunk[0]), targets[idx]
