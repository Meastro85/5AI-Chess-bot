from enum import Enum

class PieceValue(Enum):
    PAWN = 1
    KNIGHT = 3
    BISHOP = 3
    ROOK = 5
    QUEEN = 9
    KING = 0

MAX_NON_PAWN_MATERIAL = 62