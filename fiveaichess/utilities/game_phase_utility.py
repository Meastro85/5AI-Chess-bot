from enum import Enum

import chess
from chess import Board

from fiveaichess.utilities.non_pawn_material_utility import NonPawnMaterialUtility
from fiveaichess.utilities.undeveloped_minor_pieces_utility import (
    UndevelopedMinorPiecesUtility,
)


class GamePhase(Enum):
    OPENING = "opening"
    MIDDLEGAME = "middlegame"
    ENDGAME = "endgame"


class GamePhaseUtility:
    def __init__(self):
        self.material_utility = NonPawnMaterialUtility()
        self.undeveloped_pieces_utility = UndevelopedMinorPiecesUtility()

    def get_game_phase(self, board: Board) -> GamePhase:
        material_ratio = (
            self.material_utility.get_non_pawn_material(board)
            / self.material_utility.MAX_MATERIAL
        )

        if material_ratio <= 0.26:
            return GamePhase.ENDGAME

        can_still_castle = (
            board.has_castling_rights(chess.WHITE)
            or board.has_castling_rights(chess.BLACK)
        )
        undeveloped = self.undeveloped_pieces_utility.get_undeveloped_minor_pieces(board)
        if (
            board.fullmove_number <= 12
            and (undeveloped >= 3 or can_still_castle)
            and material_ratio >= 0.75
        ):
            return GamePhase.OPENING

        return GamePhase.MIDDLEGAME
