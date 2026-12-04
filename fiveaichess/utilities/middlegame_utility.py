import chess
from chess import Board

from fiveaichess.heuristics.middlegame import evaluate_middlegame
from fiveaichess.utilities.utility import Utility


class MiddlegameUtility(Utility):
    """Middenspel-evaluatie (ticket 10) in pionnen, vanuit wit: hoog is goed voor wit."""

    def board_value(self, board: Board) -> float:
        value = evaluate_middlegame(board) / 100
        return value if board.turn == chess.WHITE else -value
