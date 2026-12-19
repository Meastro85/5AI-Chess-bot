"""Het cnn van ticket 13 fase 2b rekenen in de bot, uit mg_cnn_v<n>.json (BatchNorm is al verrekend). Geen torch.

Alleen de diepte-uitvoer: één keer per zet, op de wortelstelling. numpy is nodig en wordt pas hier geïmporteerd,
zodat een bot zonder numpy gewoon speelt (zonder cnn).
"""
import chess
import numpy as np

PIECES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
MAX_DEPTH = 50
NAMES = ("conv1", "conv2", "conv3", "conv4", "layer1", "layer_cp", "layer_diepte")


def encode_board(board: chess.Board) -> np.ndarray:
    """Dezelfde codering als fiveaichess.nn.data.encode_board: (17, 8, 8)."""
    planes = np.zeros((17, 8, 8), dtype=np.float32)
    for sq, piece in board.piece_map().items():
        planes[PIECES.index(piece.piece_type) + (0 if piece.color == chess.WHITE else 6), chess.square_rank(sq), chess.square_file(sq)] = 1
    planes[12] = board.turn == chess.WHITE
    for i, (color, kingside) in enumerate(((chess.WHITE, True), (chess.WHITE, False), (chess.BLACK, True), (chess.BLACK, False))):
        planes[13 + i] = board.has_kingside_castling_rights(color) if kingside else board.has_queenside_castling_rights(color)
    return planes


def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray, padding: int) -> np.ndarray:
    """x (C, 8, 8), w (O, C, k, k) -> (O, 8, 8)."""
    out_ch, in_ch, k, _ = w.shape
    xp = np.pad(x, ((0, 0), (padding, padding), (padding, padding)))
    cols = np.stack([xp[:, i:i + 8, j:j + 8] for i in range(k) for j in range(k)], axis=1)  # (C, k*k, 8, 8)
    return np.einsum("ock,ckhw->ohw", w.reshape(out_ch, in_ch, k * k), cols) + b[:, None, None]


class CnnNet:
    def __init__(self, data: dict):
        layers = {l["naam"]: l for l in data["lagen"]}
        if tuple(layers) != NAMES:
            raise ValueError(f"het cnn verwacht de lagen {NAMES}, het bestand heeft {tuple(layers)}")
        self.w = {n: (np.asarray(l["gewicht"], dtype=np.float32), np.asarray(l["bias"], dtype=np.float32), l.get("padding", 0))
                  for n, l in layers.items()}
        self.scale = np.asarray(data["scale"], dtype=np.float32)
        self.median = data["meta"]["diepte_mediaan"]  # de mediaan van het label: complexiteit 1 = een gewone stelling

    def _trunk(self, board: np.ndarray, f: np.ndarray) -> np.ndarray:
        relu = lambda x: np.maximum(x, 0)  # noqa: E731
        x1 = relu(_conv(board, *self.w["conv1"]))
        x = relu(_conv(x1, *self.w["conv2"]))
        x = relu(x1 + _conv(x, *self.w["conv3"]))  # residueel op conv1
        flat = relu(_conv(x, *self.w["conv4"])).reshape(-1)  # (512,) in dezelfde volgorde als torch Flatten
        w, b, _ = self.w["layer1"]
        return relu(w @ np.concatenate([flat, f]) + b)

    def _hidden(self, board: chess.Board):
        """De uitvoer van layer1 voor het bord en voor het gespiegelde bord (met -f), zoals bij het trainen."""
        from fiveaichess.trainingsdata.dataset import _mg_vector  # pas hier: dataset importeert config
        from fiveaichess.heuristics import config as cfg
        vec = _mg_vector(board)
        f = (np.array([vec[k] for k in cfg.MG_WEIGHTS] + [1.0 if board.turn == chess.WHITE else -1.0], dtype=np.float32) / self.scale)
        return self._trunk(encode_board(board), f), self._trunk(encode_board(board.mirror()), -f)

    def predict_correction(self, board: chess.Board) -> float:
        """cp-correctie van het cnn bovenop zijn lineaire lijn, vanuit wit: (c(x) - c(spiegel)) / 2, de bias valt weg."""
        h, h_mirrored = self._hidden(board)
        w, _, _ = self.w["layer_cp"]
        return float(w[0] @ (h - h_mirrored)) / 2

    def predict_depth(self, board: chess.Board) -> float:
        """Geschatte stabiliteitsdiepte van de stelling (0 tot 50); een gespiegelde stelling geeft hetzelfde."""
        h, h_mirrored = self._hidden(board)
        w, b, _ = self.w["layer_diepte"]
        z = (float(w[0] @ h + b[0]) + float(w[0] @ h_mirrored + b[0])) / 2
        return MAX_DEPTH / (1 + np.exp(-z))
