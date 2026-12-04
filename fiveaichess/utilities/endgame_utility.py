import chess
from chess import Board

from fiveaichess.heuristics.endgame import evaluate_game
from fiveaichess.utilities.utility import Utility


class EndgameUtility(Utility):
    """Middenspel- en eindspel-evaluatie (ticket 10 en 11), ingeblend naar de fase, in pionnen vanuit wit."""

    def board_value(self, board: Board) -> float:
        value = evaluate_game(board) / 100
        return value if board.turn == chess.WHITE else -value
