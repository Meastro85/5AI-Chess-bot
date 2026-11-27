import chess
from chess import Board

from common.common import PieceValue
from fiveaichess.utilities.utility import Utility


class MaterialUtility(Utility):
    """Materiaal-evaluatie: waarde van wit minus waarde van zwart (pion=1 ... dame=9)."""

    PIECE_VALUES = {
        chess.PAWN: PieceValue.PAWN.value,
        chess.KNIGHT: PieceValue.KNIGHT.value,
        chess.BISHOP: PieceValue.BISHOP.value,
        chess.ROOK: PieceValue.ROOK.value,
        chess.QUEEN: PieceValue.QUEEN.value,
    }

    def board_value(self, board: Board) -> float:
        total = 0
        for piece_type, value in self.PIECE_VALUES.items():
            total += value * len(board.pieces(piece_type, chess.WHITE))
            total -= value * len(board.pieces(piece_type, chess.BLACK))
        return total
