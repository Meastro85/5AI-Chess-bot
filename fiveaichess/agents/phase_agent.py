import random
import time

import chess
from chess import Board, Move

from fiveaichess.agents.agent import Agent


class PhaseAgent(Agent):
    def calculate_move(self, board: Board, constraints: dict[str, int] = {}) -> Move:
        start_time = time.time()
        flip_value = 1 if board.turn == chess.WHITE else -1
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("Cannot calculate a move when the board has no legal moves")

        best_move = random.choice(legal_moves)
        best_utility = float("-inf")

        for move in legal_moves:
            if time.time() - start_time > self.time_limit_move:
                break

            board.push(move)
            try:
                value = flip_value * self.utility.board_value(board)
            finally:
                board.pop()

            if value > best_utility:
                best_move = move
                best_utility = value

        return best_move
