from typing import TypedDict

import chess
from chess import Board, Move

from common.common import MAX_NON_PAWN_MATERIAL, PieceValue
from fiveaichess.utilities.non_pawn_material_utility import NonPawnMaterialUtility


class _HistoryFeatures(TypedDict):
    pawn_moves: float
    piece_moves: float
    move_count: float
    queen_moved_early: float
    castling_status: float | None


class OpeningPhaseFeatureExtractor:
    FEATURE_NAMES = (
        "captured_material",
        "hanging_material",
        "check_or_mate_threat",
        "king_safety",
        "piece_moved_before",
        "developed_minors",
        "queen_movement",
        "central_control",
        "lane_opening",
        "pawn_structure_damage",
        "castling_status",
        "opening_progress",
        "safe_retreat",
    )
    INITIAL_WEIGHTS = (
        0.25,
        -0.35,
        0.25,
        0.5,
        -0.35,
        0.3,
        -0.1,
        0.05,
        0.02,
        -0.35,
        0.35,
        0.0,
        0.35,
    )
    CENTER_SQUARES = tuple(
        chess.square(file, rank)
        for file in range(2, 6)
        for rank in range(2, 6)
    )
    INNER_CENTER_SQUARES = (chess.D4, chess.E4, chess.D5, chess.E5)
    MAX_CENTER_DISTANCE = 7
    LANE_MOBILITY_NORMALIZER = 8
    MATERIAL_VALUES = {
        chess.PAWN: PieceValue.PAWN.value,
        chess.KNIGHT: PieceValue.KNIGHT.value,
        chess.BISHOP: PieceValue.BISHOP.value,
        chess.ROOK: PieceValue.ROOK.value,
        chess.QUEEN: PieceValue.QUEEN.value,
        chess.KING: PieceValue.KING.value,
    }

    def __init__(self):
        self.material_utility = NonPawnMaterialUtility()

    def extract_features(
        self, board: Board, color: chess.Color, move: Move
    ) -> list[float]:
        if color != board.turn:
            raise ValueError("The perspective color must be the side to move")
        if move not in board.legal_moves:
            raise ValueError("The candidate move must be legal on the given board")

        next_board = board.copy(stack=True)
        next_board.push(move)
        history = self._history_features(next_board, color)

        features = [
            self._captured_material(board, next_board, color, move),
            self._hanging_material(next_board, color),
            self._check_or_mate_threat(next_board),
            self._king_safety(next_board, color),
            self._piece_moved_before(board, move),
            self._developed_minors(next_board, color),
            history["queen_moved_early"],
            self._central_control(next_board, color),
            self._lane_opening(board, next_board, color),
            self._pawn_structure_damage(next_board, color),
            self._castling_status(
                next_board, color, history["castling_status"]
            ),
            self._opening_progress(next_board),
            self._safe_retreat(board, next_board, color, move),
        ]
        return [float(value) for value in features]

    def _history_features(self, board: Board, color: chess.Color) -> _HistoryFeatures:
        replay = board.root()
        pawn_moves = 0
        piece_moves = 0
        move_count = 0
        queen_moved_early = False
        castling_status = None

        for move in board.move_stack:
            piece = replay.piece_at(move.from_square)
            if piece is None:
                raise ValueError(
                    "Move history contains a move without a piece on its source square"
                )
            if piece.color == color:
                move_count += 1
                if piece.piece_type == chess.PAWN:
                    pawn_moves += 1
                else:
                    piece_moves += 1
                if piece.piece_type == chess.QUEEN and replay.fullmove_number <= 12:
                    queen_moved_early = True
                if piece.piece_type == chess.KING and replay.is_castling(move):
                    castling_status = (
                        1.0
                        if chess.square_file(move.to_square)
                        > chess.square_file(move.from_square)
                        else 0.5
                    )
            replay.push(move)

        return {
            "pawn_moves": float(pawn_moves),
            "piece_moves": float(piece_moves),
            "move_count": float(move_count),
            "queen_moved_early": float(queen_moved_early),
            "castling_status": castling_status,
        }

    def _piece_moved_before(self, board: Board, move: Move) -> float:
        replay = board.root()
        identities = {square: square for square in replay.piece_map()}
        moved_identities = set()

        for previous_move in board.move_stack:
            piece = replay.piece_at(previous_move.from_square)
            if piece is None:
                raise ValueError(
                    "Move history contains a move without a piece on its source square"
                )
            moving_id = identities.get(previous_move.from_square)
            is_castling = replay.is_castling(previous_move)
            if replay.is_capture(previous_move):
                capture_square = previous_move.to_square
                if replay.is_en_passant(previous_move):
                    capture_square += -8 if piece.color == chess.WHITE else 8
                identities.pop(capture_square, None)

            identities.pop(previous_move.from_square, None)
            identities.pop(previous_move.to_square, None)
            if moving_id is not None:
                moved_identities.add(moving_id)
                identities[previous_move.to_square] = moving_id

            if is_castling:
                rank = chess.square_rank(previous_move.from_square)
                king_side = (
                    chess.square_file(previous_move.to_square)
                    > chess.square_file(previous_move.from_square)
                )
                rook_from = chess.square(7 if king_side else 0, rank)
                rook_to = chess.square(5 if king_side else 3, rank)
                rook_id = identities.pop(rook_from, None)
                identities.pop(rook_to, None)
                if rook_id is not None:
                    moved_identities.add(rook_id)
                    identities[rook_to] = rook_id
            replay.push(previous_move)

        return float(identities.get(move.from_square) in moved_identities)

    def _captured_material(
        self,
        board: Board,
        next_board: Board,
        color: chess.Color,
        move: Move,
    ) -> float:
        moving_piece = board.piece_at(move.from_square)
        if moving_piece is None:
            return 0.0

        capture_square = move.to_square
        captured_piece = board.piece_at(capture_square)
        if board.is_en_passant(move):
            captured_piece = board.piece_at(
                capture_square - 8
                if moving_piece.color == chess.WHITE
                else capture_square + 8
            )
        if captured_piece is None:
            return 0.0

        gain = self.MATERIAL_VALUES[captured_piece.piece_type]
        moved_value = self.MATERIAL_VALUES[moving_piece.piece_type]
        enemy_attackers = self._un_pinned_attackers(
            next_board, not color, move.to_square
        )
        if enemy_attackers:
            net_gain = gain - moved_value
            if self._un_pinned_attackers(next_board, color, move.to_square):
                net_gain += min(
                    self.MATERIAL_VALUES[
                        next_board.piece_at(square).piece_type
                    ]
                    for square in enemy_attackers
                    if next_board.piece_at(square) is not None
                )
        else:
            net_gain = gain
        return self._clamp(
            net_gain / PieceValue.QUEEN.value,
            -1.0,
            1.0,
        )

    def _hanging_material(self, board: Board, color: chess.Color) -> float:
        hanging_material = 0
        for piece_type in (
            chess.PAWN,
            chess.KNIGHT,
            chess.BISHOP,
            chess.ROOK,
            chess.QUEEN,
        ):
            for square in board.pieces(piece_type, color):
                enemy_attackers = self._un_pinned_attackers(
                    board, not color, square
                )
                own_defenders = self._un_pinned_attackers(
                    board, color, square
                )
                if enemy_attackers and len(enemy_attackers) > len(own_defenders):
                    hanging_material += self.MATERIAL_VALUES[piece_type]
        return self._clamp(
            hanging_material / PieceValue.QUEEN.value,
            0.0,
            1.0,
        )

    def _check_or_mate_threat(self, board: Board) -> float:
        if board.is_checkmate():
            return 1.0
        if board.is_check():
            return 0.5
        return 0.0

    def _king_safety(self, board: Board, color: chess.Color) -> float:
        king_square = board.king(color)
        if king_square is None:
            return 0.0

        king_file = chess.square_file(king_square)
        king_rank = chess.square_rank(king_square)
        home_rank = 0 if color == chess.WHITE else 7
        rank_step = 1 if color == chess.WHITE else -1
        shield_rank = king_rank + rank_step
        pawn_shield = 0
        if 0 <= shield_rank < 8:
            for file in range(max(0, king_file - 1), min(8, king_file + 2)):
                pawn = board.piece_at(chess.square(file, shield_rank))
                if pawn is not None and pawn.color == color and pawn.piece_type == chess.PAWN:
                    pawn_shield += 1

        enemy_attacks = sum(
            bool(board.attackers(not color, square))
            for square in chess.scan_reversed(board.occupied_co[color])
        )
        castled_squares = (
            {chess.G1, chess.C1}
            if color == chess.WHITE
            else {chess.G8, chess.C8}
        )
        value = pawn_shield / 3.0
        if king_square in castled_squares:
            value += 0.5
        elif king_file in range(3, 6) and abs(king_rank - home_rank) <= 2:
            value -= 0.5
        value -= min(0.5, enemy_attacks / 20.0)
        return self._clamp(value, -1.0, 1.0)

    def _developed_minors(self, board: Board, color: chess.Color) -> float:
        home_squares = (
            (chess.B1, chess.C1, chess.F1, chess.G1)
            if color == chess.WHITE
            else (chess.B8, chess.C8, chess.F8, chess.G8)
        )
        minors = board.pieces(chess.KNIGHT, color) | board.pieces(chess.BISHOP, color)
        undeveloped = sum(square in minors for square in home_squares)
        return self._clamp((len(minors) - undeveloped) / 3.0, 0.0, 1.0)

    def _central_control(self, board: Board, color: chess.Color) -> float:
        control_diff = 0
        for square in self.INNER_CENTER_SQUARES:
            control_diff += int(bool(board.attackers(color, square)))
            control_diff -= int(bool(board.attackers(not color, square)))

        own_pawns = sum(
            square in board.pieces(chess.PAWN, color)
            for square in self.INNER_CENTER_SQUARES
        )
        opponent_pawns = sum(
            square in board.pieces(chess.PAWN, not color)
            for square in self.INNER_CENTER_SQUARES
        )
        pawn_diff = (own_pawns - opponent_pawns) / 4.0
        return self._clamp(
            control_diff / 4.0 + pawn_diff,
            -1.0,
            1.0,
        )

    def _lane_opening(
        self, board: Board, next_board: Board, color: chess.Color
    ) -> float:
        mobility_before = sum(
            len(board.attacks(square))
            for piece_type in (chess.BISHOP, chess.ROOK)
            for square in board.pieces(piece_type, color)
        )
        mobility_after = sum(
            len(next_board.attacks(square))
            for piece_type in (chess.BISHOP, chess.ROOK)
            for square in next_board.pieces(piece_type, color)
        )
        return self._clamp(
            (mobility_after - mobility_before) / self.LANE_MOBILITY_NORMALIZER,
            -1.0,
            1.0,
        )

    def _pawn_structure_damage(self, board: Board, color: chess.Color) -> float:
        pawn_squares = board.pieces(chess.PAWN, color)
        doubled = 0
        isolated = 0
        for square in pawn_squares:
            file = chess.square_file(square)
            rank = chess.square_rank(square)
            if any(
                chess.square(file, other_rank) in pawn_squares
                for other_rank in range(8)
                if other_rank != rank
            ):
                doubled += 1
            neighbor_files = (file - 1, file + 1)
            if not any(
                chess.square(neighbor_file, neighbor_rank) in pawn_squares
                for neighbor_file in neighbor_files
                if 0 <= neighbor_file < 8
                for neighbor_rank in range(8)
            ):
                isolated += 1
        return self._clamp((doubled + isolated) / 8.0, 0.0, 1.0)

    def _castling_status(
        self, board: Board, color: chess.Color, castled_status: float | None
    ) -> float:
        if castled_status is not None:
            return castled_status
        return 0.0 if board.has_castling_rights(color) else -0.5

    def _opening_progress(self, board: Board) -> float:
        move_progress = min(1.0, board.fullmove_number / 12.0)
        material_loss = self._clamp(
            (
                MAX_NON_PAWN_MATERIAL
                - self.material_utility.get_non_pawn_material(board)
            )
            / 12.0,
            0.0,
            1.0,
        )
        return (move_progress + material_loss) / 2.0

    def _safe_retreat(
        self,
        board: Board,
        next_board: Board,
        color: chess.Color,
        move: Move,
    ) -> float:
        moved_piece = board.piece_at(move.from_square)
        if moved_piece is None:
            return 0.0
        if moved_piece.piece_type not in (
            chess.KNIGHT,
            chess.BISHOP,
            chess.ROOK,
            chess.QUEEN,
        ):
            return 0.0

        source = move.from_square
        source_enemy_attackers = board.attackers(not color, source)
        source_own_defenders = board.attackers(color, source)
        enemy_attack_value = sum(
            self.MATERIAL_VALUES[
                board.piece_at(square).piece_type
            ]
            for square in source_enemy_attackers
            if board.piece_at(square) is not None
        )
        defender_value = sum(
            self.MATERIAL_VALUES[
                board.piece_at(square).piece_type
            ]
            for square in source_own_defenders
            if board.piece_at(square) is not None
        )
        moved_value = self.MATERIAL_VALUES[moved_piece.piece_type]
        source_was_pressure = (
            bool(source_enemy_attackers)
            and enemy_attack_value < moved_value
        )

        destination_enemy_attackers = next_board.attackers(
            not color, move.to_square
        )
        destination_own_defenders = next_board.attackers(
            color, move.to_square
        )
        destination_enemy_value = sum(
            self.MATERIAL_VALUES[
                next_board.piece_at(square).piece_type
            ]
            for square in destination_enemy_attackers
            if next_board.piece_at(square) is not None
        )
        destination_defender_value = sum(
            self.MATERIAL_VALUES[
                next_board.piece_at(square).piece_type
            ]
            for square in destination_own_defenders
            if next_board.piece_at(square) is not None
        )
        destination_is_safer = (
            destination_enemy_value <= destination_defender_value
        )

        if source_was_pressure and destination_is_safer:
            return 1.0
        if source_was_pressure:
            return 0.25
        return 0.0

    @staticmethod
    def _un_pinned_attackers(
        board: Board, color: chess.Color, square: chess.Square
    ) -> tuple[chess.Square, ...]:
        return tuple(
            attacker
            for attacker in board.attackers(color, square)
            if not board.is_pinned(color, attacker)
        )

    @staticmethod
    def _clamp(value: float, lower: float, upper: float) -> float:
        return max(lower, min(upper, value))
