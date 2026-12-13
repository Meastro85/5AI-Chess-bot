"""NNUE in de bot (spec 10). Nu: de actieve inputs, gedeeld door de training en (in stap 5) de bot."""
import chess

PAD = 768  # opvulling tot 32 inputs per perspectief (EmbeddingBag telt die rij niet mee)


def indices(board: chess.Board) -> tuple[list[int], list[int]]:
    """Actieve inputs (stuktype - 1 + 6 * [stuk van de tegenstander]) * 64 + veld, voor de speler aan zet en voor de
    andere kant. Elke kant ziet zichzelf als wit: voor zwart is het bord verticaal gespiegeld (veld ^ 56)."""
    white, black = [], []
    own_white = board.occupied_co[chess.WHITE]
    for base, bb in ((0, board.pawns), (64, board.knights), (128, board.bishops), (192, board.rooks),
                     (256, board.queens), (320, board.kings)):  # bitboards: ~4x sneller dan piece_map() in elk blad
        for sq in chess.scan_forward(bb):
            if own_white >> sq & 1:
                white.append(base + sq)
                black.append(base + 384 + (sq ^ 56))
            else:
                white.append(base + 384 + sq)
                black.append(base + (sq ^ 56))
    return (white, black) if board.turn == chess.WHITE else (black, white)


class NnueNet:
    """Het bevroren NNUE-deel uit nnue_v<n>.json, met numpy (geen torch). `heads(board)` = (kop_mg, kop_eg) in cp."""

    def __init__(self, data: dict):
        import numpy as np  # pas hier: zonder numpy speelt de bot met de heuristiek alleen
        layers = {l["naam"]: l for l in data["lagen"]}
        if set(layers) != {"layer_acc", "layer2", "layer_mg", "layer_eg"}:
            raise ValueError(f"de NNUE verwacht layer_acc, layer2, layer_mg en layer_eg, het bestand heeft {sorted(layers)}")
        f = lambda name, part: np.asarray(layers[name][part], dtype=np.float32)  # noqa: E731
        self.np = np
        self.w1 = f("layer_acc", "gewicht")                                       # (768, 64)
        self.b1 = np.tile(f("layer_acc", "bias"), 2)                              # (128,): beide perspectieven
        self.w2, self.b2 = f("layer2", "gewicht"), f("layer2", "bias")            # (32, 128), (32,)
        self.v = np.concatenate([f("layer_mg", "gewicht"), f("layer_eg", "gewicht")])   # (2, 32)
        self.c = np.concatenate([f("layer_mg", "bias"), f("layer_eg", "bias")])         # (2,)

    def heads(self, board: chess.Board) -> tuple[float, float]:
        np = self.np
        zet, ander = indices(board)  # even lang: elk stuk staat in beide perspectieven
        acc = self.w1[zet + ander].reshape(2, len(zet), 64).sum(1).reshape(128)   # [aan zet, ander]
        h1 = np.minimum(np.maximum(acc + self.b1, 0.0), 1.0)                      # (128,), clipped ReLU
        h2 = np.minimum(np.maximum(self.w2 @ h1 + self.b2, 0.0), 1.0)             # (32,)
        mg, eg = self.v @ h2 + self.c
        return float(mg), float(eg)
