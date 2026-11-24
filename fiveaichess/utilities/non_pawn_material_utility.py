import chess
from chess import Board

from common.common import MAX_NON_PAWN_MATERIAL, PieceValue


class NonPawnMaterialUtility:
    MAX_MATERIAL = MAX_NON_PAWN_MATERIAL
    PIECE_VALUES = {
        chess.KNIGHT: PieceValue.KNIGHT.value,
        chess.BISHOP: PieceValue.BISHOP.value,
        chess.ROOK: PieceValue.ROOK.value,
        chess.QUEEN: PieceValue.QUEEN.value,
    }

    def get_non_pawn_material(self, board: Board) -> int:
        return sum(
            len(board.pieces(piece_type, color)) * value
            for piece_type, value in self.PIECE_VALUES.items()
            for color in (chess.WHITE, chess.BLACK)
        )
