"""NNUE in de bot (spec 10). Nu: de actieve inputs, gedeeld door de training en (in stap 5) de bot."""
import os

import chess

PAD = 768  # opvulling tot 32 inputs per perspectief (EmbeddingBag telt die rij niet mee)
ACC_CHECK = os.getenv("FIVEAICHESS_NNUE_ACC_CHECK") == "1"  # spec 12: elke evaluatie vergelijken met een volledige herberekening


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


def _index(piece_type: int, color: bool, square: int) -> tuple[int, int]:
    """Spec 12: de input van één stuk in (wit perspectief, zwart perspectief); dezelfde formule als `indices`."""
    base = (piece_type - 1) * 64
    if color == chess.WHITE:
        return base + square, base + 384 + (square ^ 56)
    return base + 384 + square, base + (square ^ 56)


def _delta(board: chess.Board, move: chess.Move) -> tuple[list, list]:
    """(weg, erbij) als (stuktype, kleur, veld), te berekenen vóór board.push(move).
    shortcut: rokade in standaardnotatie (e1g1/e1c1), geen chess960; nodig als de bot ooit 960 speelt."""
    color, frm, to = board.turn, move.from_square, move.to_square
    piece = board.piece_type_at(frm)
    if board.is_castling(move):
        rank = chess.square_rank(frm)
        rook_from, rook_to = (7, 5) if chess.square_file(to) > chess.square_file(frm) else (0, 3)
        return ([(chess.KING, color, frm), (chess.ROOK, color, chess.square(rook_from, rank))],
                [(chess.KING, color, to), (chess.ROOK, color, chess.square(rook_to, rank))])
    gone = [(piece, color, frm)]
    if board.is_en_passant(move):
        gone.append((chess.PAWN, not color, to - 8 if color == chess.WHITE else to + 8))
    else:
        captured = board.piece_type_at(to)
        if captured:
            gone.append((captured, not color, to))
    return gone, [(move.promotion or piece, color, to)]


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

        self.board = None   # spec 12: het bord dat de accumulator volgt (de zoekboom), of None
        self.base = 0
        self.stack = []     # per ply (wit perspectief, zwart perspectief), elk (64,) zonder bias

    # --- spec 12: accumulator. Alleen voor `self.board`; elk ander bord rekent alles opnieuw.
    def reset(self, board: chess.Board) -> None:
        white, black = indices(board)
        if board.turn == chess.BLACK:
            white, black = black, white
        self.board, self.stack = board, [(self.w1[white].sum(0), self.w1[black].sum(0))]
        self.base = len(board.move_stack) - 1  # zet de zoeker een zet buiten push/pop om, dan klopt de lengte niet meer

    def _follows(self, board: chess.Board) -> bool:
        return board is self.board and len(board.move_stack) - self.base == len(self.stack)

    def push(self, board: chess.Board, move: chess.Move) -> None:
        if self._follows(board):
            white, black = self.stack[-1]
            gone, new = _delta(board, move)
            for item in gone:
                iw, ib = _index(*item)
                white, black = white - self.w1[iw], black - self.w1[ib]
            for item in new:
                iw, ib = _index(*item)
                white, black = white + self.w1[iw], black + self.w1[ib]
            self.stack.append((white, black))
        board.push(move)

    def pop(self, board: chess.Board) -> None:
        if self._follows(board):
            self.stack.pop()
        board.pop()

    def heads(self, board: chess.Board) -> tuple[float, float]:
        np = self.np
        if self._follows(board):
            white, black = self.stack[-1]
            acc = np.concatenate((white, black) if board.turn == chess.WHITE else (black, white))
            if ACC_CHECK:
                zet, ander = indices(board)
                full = self.w1[zet + ander].reshape(2, len(zet), 64).sum(1).reshape(128)
                assert np.allclose(acc, full, atol=1e-4), f"accumulator loopt uit de pas: {board.fen()}"
        else:
            zet, ander = indices(board)  # even lang: elk stuk staat in beide perspectieven
            acc = self.w1[zet + ander].reshape(2, len(zet), 64).sum(1).reshape(128)   # [aan zet, ander]
        h1 = np.minimum(np.maximum(acc + self.b1, 0.0), 1.0)                      # (128,), clipped ReLU
        h2 = np.minimum(np.maximum(self.w2 @ h1 + self.b2, 0.0), 1.0)             # (32,)
        mg, eg = self.v @ h2 + self.c
        return float(mg), float(eg)
