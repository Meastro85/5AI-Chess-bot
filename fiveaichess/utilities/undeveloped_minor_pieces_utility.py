import chess
from chess import Board


class UndevelopedMinorPiecesUtility:
    def get_undeveloped_minor_pieces(self, board: Board) -> int:
        white_home = chess.SquareSet([chess.B1, chess.C1, chess.F1, chess.G1])
        black_home = chess.SquareSet([chess.B8, chess.C8, chess.F8, chess.G8])
        white_minors = board.pieces(chess.KNIGHT, chess.WHITE) | board.pieces(
            chess.BISHOP, chess.WHITE
        )
        black_minors = board.pieces(chess.KNIGHT, chess.BLACK) | board.pieces(
            chess.BISHOP, chess.BLACK
        )
        return len(white_minors & white_home) + len(black_minors & black_home)
