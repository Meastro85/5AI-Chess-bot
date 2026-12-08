"""Modellen voor het middenspel (ticket 13), zoals models.py in het deep learning-lab."""
from pathlib import Path

import torch

from fiveaichess.heuristics.gewichten_json import read_model, write_model
from fiveaichess.nn.data import FEATURES, MAX_DEPTH


class LinearEvalModel(torch.nn.Module):
    """Lineair model: eval = w · features, in centipion vanuit wit. Dezelfde formule als evaluate_middlegame.

    De kenmerken worden gedeeld door hun standaardafwijking (`scale`), zodat ze op een vergelijkbare schaal leren.
    Geen bias: wit min zwart moet bij een gespiegelde stelling exact het tegengestelde geven.
    """

    def __init__(self, scale: torch.Tensor, init_weights_cp: torch.Tensor):
        super().__init__()
        self.register_buffer("scale", scale.clone())                   # (23,)
        self.linear_layer = torch.nn.Linear(len(FEATURES), 1, bias=False)
        with torch.no_grad():
            self.linear_layer.weight[:] = init_weights_cp * scale      # start exact bij de beginwaarden

    def forward(self, x: torch.Tensor):
        return self.linear_layer(x / self.scale)                       # (B, 23) -> (B, 1)

    def freeze(self, names) -> None:
        """Deze kenmerken leren niet mee. Vast materiaal houdt de schaal (pion = 100 cp) gelijk aan de eindspel-evaluatie."""
        mask = torch.tensor([[0.0 if k in names else 1.0 for k in FEATURES]])
        self.linear_layer.weight.register_hook(lambda grad: grad * mask.to(grad.device))  # het masker blijft op de cpu, de gradiënt kan op de gpu staan

    def freeze_all(self) -> None:
        """Na het trainen: alle lagen vast, evaluatiemodus. De bot rekent dan met vaste getallen."""
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def weights_cp(self) -> torch.Tensor:
        """Terug naar centipion: dit zijn de getallen voor MG_WEIGHTS en MG_TEMPO."""
        return self.linear_layer.weight.detach()[0] / self.scale

    def effective_weights_cp(self, x: torch.Tensor) -> torch.Tensor:
        return self.weights_cp()


class MlpEvalModel(torch.nn.Module):
    """eval = lineair(f) + correctie(f), in centipion vanuit wit (was ResidualEvalModel).

    De lineaire lijn staat vast; de MLP (`layer1`, `activation`, `layer2`) leert alleen wat die som mist. De
    uitgangslaag start op nul, dus bij de start is dit model exact het lineaire model. De correctie is oneven in f
    (`(g(f) - g(-f)) / 2`), zodat een gespiegelde stelling nog steeds precies het tegengestelde geeft.
    """

    def __init__(self, scale: torch.Tensor, init_weights_cp: torch.Tensor, hidden: int = 32):
        super().__init__()
        self.register_buffer("scale", scale.clone())                   # (23,)
        self.linear_layer = torch.nn.Linear(len(FEATURES), 1, bias=False)
        with torch.no_grad():
            self.linear_layer.weight[:] = init_weights_cp * scale
        self.linear_layer.weight.requires_grad = False                 # MG_WEIGHTS blijven vast
        self.layer1 = torch.nn.Linear(len(FEATURES), hidden)           # (B, 23) -> (B, hidden)
        self.activation = torch.nn.ReLU()
        self.layer2 = torch.nn.Linear(hidden, 1)                       # (B, hidden) -> (B, 1)
        torch.nn.init.zeros_(self.layer2.weight)
        torch.nn.init.zeros_(self.layer2.bias)

    def correction(self, f: torch.Tensor):
        x = self.activation(self.layer1(f))                            # (B, 23) -> (B, hidden)
        return self.layer2(x)                                          # (B, hidden) -> (B, 1)

    def forward(self, x: torch.Tensor):
        f = x / self.scale                                             # (B, 23)
        return self.linear_layer(f) + (self.correction(f) - self.correction(-f)) / 2

    def load_layers(self, data: dict) -> None:
        """Verder trainen: de lagen uit een mg_mlp_v<n>.json (dezelfde vorm; `scale` en de lineaire lijn komen van de run zelf)."""
        with torch.no_grad():
            for layer, saved in zip((self.layer1, self.layer2), data["lagen"]):
                layer.weight[:] = torch.tensor(saved["gewicht"])
                layer.bias[:] = torch.tensor(saved["bias"])

    def freeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def weights_cp(self) -> torch.Tensor:
        return self.linear_layer.weight.detach()[0] / self.scale

    def effective_weights_cp(self, x: torch.Tensor) -> torch.Tensor:
        """Gemiddelde helling d(eval)/d(kenmerk) over de stellingen x: het "gewicht" van elk kenmerk inclusief de correctie.

        Bij het lineaire deel is dit exact het gewicht; de MLP laat het per stelling afwijken, dus het is een gemiddelde.
        """
        x = x.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(self.forward(x).sum(), x)
        return grad.mean(dim=0)


class CnnEvalModel(torch.nn.Module):
    """cnn op het bord + de 23 kenmerken. Uitvoer (B, 2): [cp vanuit wit, diepte van 0 tot 50].

    eval = lineair(f) + correctie, zoals mlp, maar de correctie ziet ook het bord. De lagen heten zoals in
    het deep learning-lab (`conv1`, `layer1`, ...). Geen pooling: op welk veld iets staat telt.

    - cp is oneven: een gespiegeld bord (kleuren gewisseld) met `-f` geeft `-cp`, dus `(c(x) - c(spiegel)) / 2`.
    - diepte is even: een gespiegelde stelling is even moeilijk, dus `(d(x) + d(spiegel)) / 2`.
    """

    def __init__(self, scale: torch.Tensor, init_weights_cp: torch.Tensor, channels: int = 16, hidden: int = 64):
        super().__init__()
        self.register_buffer("scale", scale.clone())                                  # (23,)
        self.linear_layer = torch.nn.Linear(len(FEATURES), 1, bias=False)
        with torch.no_grad():
            self.linear_layer.weight[:] = init_weights_cp * scale
        self.linear_layer.weight.requires_grad = False                                # MG_WEIGHTS blijven vast
        self.conv1 = torch.nn.Conv2d(17, channels, kernel_size=3, padding=1)          # (B, 17, 8, 8) -> (B, c, 8, 8)
        self.bn1 = torch.nn.BatchNorm2d(channels)
        self.conv2 = torch.nn.Conv2d(channels, channels, kernel_size=3, padding=1)    # conv2 en conv3: residueel blok
        self.bn2 = torch.nn.BatchNorm2d(channels)
        self.conv3 = torch.nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn3 = torch.nn.BatchNorm2d(channels)
        self.conv4 = torch.nn.Conv2d(channels, 8, kernel_size=1)                      # (B, c, 8, 8) -> (B, 8, 8, 8)
        self.flatten = torch.nn.Flatten()                                             # (B, 8, 8, 8) -> (B, 512)
        self.layer1 = torch.nn.Linear(8 * 64 + len(FEATURES), hidden)                 # (B, 535) -> (B, hidden)
        self.layer_cp = torch.nn.Linear(hidden, 1)                                    # (B, hidden) -> (B, 1)
        self.layer_diepte = torch.nn.Linear(hidden, 1)
        self.activation = torch.nn.ReLU()
        for layer in (self.layer_cp, self.layer_diepte):  # start: correctie 0 en diepte 25 (= 50 * sigmoid(0))
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)

    def trunk(self, board: torch.Tensor, f: torch.Tensor):
        x1 = self.activation(self.bn1(self.conv1(board)))                             # (B, c, 8, 8)
        x = self.activation(self.bn2(self.conv2(x1)))                                 # (B, c, 8, 8)
        x = self.activation(x1 + self.bn3(self.conv3(x)))                             # skip: invoer + aanpassing
        x = self.flatten(self.activation(self.conv4(x)))                              # (B, 512)
        return self.activation(self.layer1(torch.cat([x, f], dim=1)))                 # (B, hidden): bord en kenmerken samen

    def forward(self, board: torch.Tensor, features: torch.Tensor, board_mirrored: torch.Tensor):
        f = features / self.scale                                                     # (B, 23)
        h, h_mirrored = self.trunk(board, f), self.trunk(board_mirrored, -f)
        cp = self.linear_layer(f) + (self.layer_cp(h) - self.layer_cp(h_mirrored)) / 2
        depth = MAX_DEPTH * torch.sigmoid((self.layer_diepte(h) + self.layer_diepte(h_mirrored)) / 2)
        return torch.cat([cp, depth], dim=1)                                          # (B, 2)

    def freeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = False
        self.eval()  # BatchNorm rekent dan met de vaste gemiddelden

    def weights_cp(self) -> torch.Tensor:
        return self.linear_layer.weight.detach()[0] / self.scale

    def effective_weights_cp(self, data) -> torch.Tensor:
        """Gemiddelde helling van de cp naar elk kenmerk over de stellingen (bord, kenmerken, gespiegeld bord)."""
        was_training = self.training
        self.eval()
        boards, features, mirrored = data
        grads = []
        for i in range(0, len(features), 2048):
            x = features[i:i + 2048].clone().requires_grad_(True)
            out = self.forward(boards[i:i + 2048].float(), x, mirrored[i:i + 2048].float())
            (grad,) = torch.autograd.grad(out[:, 0].sum(), x)
            grads.append(grad)
        self.train(was_training)
        return torch.cat(grads).mean(dim=0)

    def load_layers(self, data: dict) -> None:
        """Verder trainen: de volledige trainstaat (met de BatchNorm-gemiddelden) uit een mg_cnn_v<n>.json."""
        self.load_state_dict({k: torch.tensor(v) for k, v in data["trainstaat"].items()})


def _fuse(conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d | None):
    """Gewicht en bias van een convolutie, met BatchNorm erin verrekend (voor de bot, die geen BatchNorm kent)."""
    w, b = conv.weight.detach(), conv.bias.detach()
    if bn is not None:
        factor = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
        w, b = w * factor[:, None, None, None], (b - bn.running_mean) * factor + bn.bias.detach()
    return w, b


def save_cnn(model: CnnEvalModel, folder, meta: dict, vorige: str | None = None) -> Path:
    """Schrijf mg_cnn_v<n>.json: de lagen met BatchNorm verrekend (voor de bot) en de trainstaat (om verder te trainen)."""
    lst = lambda t: t.detach().cpu().tolist()  # noqa: E731
    lagen = []
    for name, conv, bn, act, skip in (("conv1", model.conv1, model.bn1, "relu", None), ("conv2", model.conv2, model.bn2, "relu", None),
                                      ("conv3", model.conv3, model.bn3, "relu", "conv1"), ("conv4", model.conv4, None, "relu", None)):
        w, b = _fuse(conv, bn)
        layer = {"naam": name, "soort": "conv", "in": conv.in_channels, "uit": conv.out_channels, "kernel": conv.kernel_size[0],
                 "padding": conv.padding[0], "activatie": act, "gewicht": lst(w), "bias": lst(b)}
        if skip:
            layer["residueel_op"] = skip  # uitvoer = activatie(conv(x) + uitvoer van `skip`)
        lagen.append(layer)
    for name, layer, act in (("layer1", model.layer1, "relu"), ("layer_cp", model.layer_cp, None), ("layer_diepte", model.layer_diepte, None)):
        lagen.append({"naam": name, "soort": "linear", "in": layer.in_features, "uit": layer.out_features, "activatie": act,
                      "gewicht": lst(layer.weight), "bias": lst(layer.bias)})
    body = {"kenmerken": list(FEATURES), "scale": lst(model.scale), "gewichten": dict(zip(FEATURES, lst(model.weights_cp()))),
            "lagen": lagen, "uitvoer": ["cp", "diepte"], "trainstaat": {k: lst(v) for k, v in model.state_dict().items()}}
    return write_model(folder, "cnn", body, meta, vorige)


def layer_changes(model: torch.nn.Module, before: dict) -> list[dict]:
    """Per laag die meeleert: de norm van gewicht en bias voor en na, en de verandering ten opzichte van de start."""
    rows = []
    for name, layer in model.named_children():
        learned = {n: p.detach() for n, p in layer.named_parameters() if p.requires_grad}
        if not learned:
            continue
        row = {"laag": name}
        for part, p in learned.items():
            old = before[f"{name}.{part}"]
            row[part] = (old.norm().item(), p.norm().item(), (p - old).norm().item())  # voor, na, verschil
        rows.append(row)
    return rows


def load_weights_json(path) -> torch.Tensor:
    """De lineaire gewichten uit een netwerkbestand (ook de oude mg_weights_v<n>.json), in cp en in de volgorde van FEATURES."""
    weights = read_model(path)["gewichten"]
    return torch.tensor([weights[k] for k in FEATURES], dtype=torch.float32)


def save_correction(model: torch.nn.Module, folder, meta: dict, vorige: str | None = None) -> Path:
    """Schrijf mg_mlp_v<n>.json met het eerstvolgende vrije nummer; nooit overschrijven.

    Gewone getallen, geen torch nodig om ze te lezen: `eval = sum(lineair_i * x_i) + (g(f) - g(-f)) / 2` met
    `f = x / scale` en `g(f) = layer2 . relu(layer1 @ f + bias1) + bias2` (laag 1 en 2 in `lagen`).
    """
    lst = lambda t: t.detach().cpu().tolist()  # noqa: E731
    w1, w2 = model.layer1, model.layer2
    lagen = [{"naam": "layer1", "soort": "linear", "in": w1.in_features, "uit": w1.out_features, "activatie": "relu",
              "gewicht": lst(w1.weight), "bias": lst(w1.bias)},
             {"naam": "layer2", "soort": "linear", "in": w2.in_features, "uit": 1, "activatie": None,
              "gewicht": lst(w2.weight), "bias": lst(w2.bias)}]
    body = {"kenmerken": list(FEATURES), "scale": lst(model.scale),
            "gewichten": dict(zip(FEATURES, lst(model.weights_cp()))),  # niet afgerond: het is het vaste deel van het model
            "lagen": lagen}
    return write_model(folder, "mlp", body, meta, vorige)


def save_weights_json(weights_cp: torch.Tensor, folder, meta: dict, vorige: str | None = None) -> Path:
    """Schrijf mg_lineair_v<n>.json met het eerstvolgende vrije nummer; een bestaand bestand wordt nooit overschreven."""
    weights = {k: round(float(w), 2) for k, w in zip(FEATURES, weights_cp)}
    return write_model(folder, "lineair", {"kenmerken": list(FEATURES), "gewichten": weights}, meta, vorige)
