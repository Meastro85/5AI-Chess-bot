import time
import random

import chess

from chess import Board, Move
from enum import Enum

from fiveaichess.agents.agent import Agent
from fiveaichess.utilities.utility import Utility

class GamePhase(Enum):
    OPENING = "opening"
    MIDDLEGAME = "middlegame"
    ENDGAME = "endgame"

class PieceValue(Enum):
    PAWN = 1
    KNIGHT = 3
    BISHOP = 3
    ROOK = 5
    QUEEN = 9
    KING = 0  # The king's value is not used in evaluation since it cannot be captured

class ChessAgent(Agent):

    name = "ChessAgent"

    author = "Simon & Vincent"

    def __init__(self, utility: Utility, time_limit_move: float):
        super().__init__(utility, time_limit_move)

    def calculate_move(self, board: Board, constraints: dict[str, int] = {}) -> Move:
        self.board = board
        start_time = time.time()
        
        # if the agent is playing as black, the utility values are flipped (negative-positive)
        flip_value = 1 if board.turn == chess.WHITE else -1
        
        best_move = random.sample(list(board.legal_moves), 1)[0]
        best_utility = 0

        # loop trough all legal moves
        for move in list(board.legal_moves):

            # check if the maximum calculation time for this move has been reached
            if time.time() - start_time > self.time_limit_move:
                break
            
            # play the move
            board.push(move)

            # determine the value of the board after this move
            value = flip_value * self.utility.board_value(board)

            # if this is better than all other previous moves, store this move and its utility
            if value > best_utility:
                best_move = move
                best_utility = value

            # revert the board to its original state
            board.pop()

        return best_move

    def get_game_phase(self, board: Board = None) -> GamePhase:
        """
        Returns the current game phase using the piece-value and move criteria
        described in Aanpak.txt.
        """
        if board is None:
            board = getattr(self, "board", None)
        if board is None:
            raise ValueError("A board must be provided or set by calculate_move")

        piece_values = {
            chess.KNIGHT: PieceValue.KNIGHT.value,
            chess.BISHOP: PieceValue.BISHOP.value,
            chess.ROOK: PieceValue.ROOK.value,
            chess.QUEEN: PieceValue.QUEEN.value,
        }

        total_piece_value = sum(
            piece_values.get(piece.piece_type, 0)
            for piece in board.piece_map().values()
        )
        percentage = total_piece_value / 62

        if percentage <= 0.20:
            return GamePhase.ENDGAME

        def king_has_castled(color: chess.Color) -> bool:
            rank = chess.WHITE if color == chess.WHITE else chess.BLACK
            king_square = chess.KING
            king_start = chess.E1 if rank == chess.WHITE else chess.E8
            king_squares = (
                (chess.G1 if rank == chess.WHITE else chess.G8),
                (chess.C1 if rank == chess.WHITE else chess.C8),
            )
            king = board.piece_at(king_start)
            if king is not None and king.color == color and king.piece_type == king_square:
                return False
            return any(
                (piece := board.piece_at(square)) is not None
                and piece.color == color
                and piece.piece_type == chess.KING
                for square in king_squares
            )

        both_castled = king_has_castled(chess.WHITE) and king_has_castled(chess.BLACK)

        if percentage >= 0.90 and board.fullmove_number < 12 and not both_castled:
            return GamePhase.OPENING

        return GamePhase.MIDDLEGAME