import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import chess
from chess import Board, Move

from features.opening_phase_feature_extractor import OpeningPhaseFeatureExtractor
from fiveaichess.agents.phase_agent import PhaseAgent
from fiveaichess.utilities.utility import Utility


@dataclass
class _PendingExperience:
    features: tuple[float, ...]
    shaped_reward: float
    position_key: tuple[str, int]
    move: Move


@dataclass(frozen=True)
class OpeningTrainingExperience:
    features: tuple[float, ...]
    reward: float
    next_features: tuple[tuple[float, ...], ...]


class OpeningPhaseAgent(PhaseAgent):
    name = "OpeningPhaseAgent"
    author = "Simon & Vincent"
    SUPERVISED_WEIGHT_LIMIT = 2.0
    SUPERVISED_WEIGHT_DECAY = 0.9995

    def __init__(
        self,
        utility: Utility,
        time_limit_move: float,
        weights_path: str | Path | None = None,
    ):
        super().__init__(utility, time_limit_move)
        self.feature_extractor = OpeningPhaseFeatureExtractor()
        self.reward_weights = self.feature_extractor.INITIAL_WEIGHTS
        self.weights = list(self.reward_weights)
        self.weights_path = (
            Path(weights_path)
            if weights_path is not None
            else Path(__file__).resolve().parents[2] / "opening_q_weights_v7.json"
        )
        self.learning_enabled = False
        self.exploration_rate = 0.0
        self.learning_rate = 0.1
        self.discount = 0.9
        self._pending: dict[chess.Color, _PendingExperience] = {}
        self.defer_updates = False
        self._training_experiences: list[OpeningTrainingExperience] = []
        self._load_weights()
        self._limit_supervised_weights()

    def configure_learning(
        self,
        *,
        enabled: bool,
        exploration_rate: float = 0.0,
        learning_rate: float = 0.1,
        discount: float = 0.9,
        defer_updates: bool = False,
    ) -> None:
        for name, value in (
            ("exploration_rate", exploration_rate),
            ("learning_rate", learning_rate),
            ("discount", discount),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError("{} must be between 0 and 1".format(name))
        self.learning_enabled = enabled
        self.exploration_rate = exploration_rate
        self.learning_rate = learning_rate
        self.discount = discount
        self.defer_updates = defer_updates

    def calculate_move(
        self, board: Board, constraints: dict[str, int] = {}
    ) -> Move:
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("Cannot calculate a move when the board has no legal moves")

        color = board.turn
        position_key = (board.fen(), len(board.move_stack))
        pending = self._pending.get(color) if self.learning_enabled else None
        if pending is not None and pending.position_key == position_key:
            return pending.move

        start_time = time.monotonic()
        candidates: list[tuple[Move, tuple[float, ...]]] = []
        for move in legal_moves:
            if candidates and time.monotonic() - start_time >= self.time_limit_move:
                break
            features = self.feature_extractor.extract_features(board, color, move)
            candidates.append((move, tuple(features)))

        tactically_safe_candidates = [
            candidate
            for candidate in candidates
            if self._is_tactically_safe(board, color, candidate[0])
        ]
        if tactically_safe_candidates:
            candidates = tactically_safe_candidates

        if self.learning_enabled:
            if pending is not None:
                next_features = tuple(features for _, features in candidates)
                if self.defer_updates:
                    self._training_experiences.append(
                        OpeningTrainingExperience(
                            pending.features,
                            pending.shaped_reward,
                            next_features,
                        )
                    )
                else:
                    next_value = max(self._q_value(features) for features in next_features)
                    self._update(
                        pending.features,
                        pending.shaped_reward,
                        next_value,
                    )

        q_values = [(move, features, self._q_value(features)) for move, features in candidates]
        if self.learning_enabled and random.random() < self.exploration_rate:
            move, selected_features = random.choice(candidates)
        else:
            best_value = max(value for _, _, value in q_values)
            best_candidates = [
                (move, features)
                for move, features, value in q_values
                if value == best_value
            ]
            move, selected_features = random.choice(best_candidates)

        if self.learning_enabled:
            self._pending[color] = _PendingExperience(
                selected_features,
                self._dot(self.reward_weights, selected_features),
                position_key,
                move,
            )

        return move

    def finish_game(self, result: str | None) -> None:
        if result is None:
            self._pending.clear()
            if self.learning_enabled and not self.defer_updates:
                self.save_weights()
            return

        rewards = {
            "1-0": {chess.WHITE: 1.0, chess.BLACK: -1.0},
            "0-1": {chess.WHITE: -1.0, chess.BLACK: 1.0},
            "1/2-1/2": {chess.WHITE: 0.0, chess.BLACK: 0.0},
        }
        if result not in rewards:
            raise ValueError("Game result must be '1-0', '0-1', '1/2-1/2', or None")

        if not self.learning_enabled:
            self._pending.clear()
            return

        for color, pending in self._pending.items():
            reward = pending.shaped_reward + rewards[result][color]
            if self.defer_updates:
                self._training_experiences.append(
                    OpeningTrainingExperience(pending.features, reward, ())
                )
            else:
                self._update(pending.features, reward, 0.0)
        self._pending.clear()
        if not self.defer_updates:
            self.save_weights()

    def drain_training_experiences(self) -> list[OpeningTrainingExperience]:
        experiences = self._training_experiences
        self._training_experiences = []
        return experiences

    def apply_training_experience(
        self, experience: OpeningTrainingExperience
    ) -> None:
        next_value = max(
            (self._q_value(features) for features in experience.next_features),
            default=0.0,
        )
        self._update(experience.features, experience.reward, next_value)

    def apply_supervised_move(
        self,
        candidates: list[tuple[Move, tuple[float, ...]]],
        teacher_move: Move,
        learning_rate: float,
    ) -> None:
        """Train the linear policy toward Stockfish's selected move."""
        if not candidates:
            raise ValueError("Cannot train on an empty candidate list")
        if learning_rate < 0.0 or learning_rate > 1.0:
            raise ValueError("learning_rate must be between 0 and 1")
        if not any(move == teacher_move for move, _ in candidates):
            raise ValueError("Stockfish's move must be a legal candidate")

        scores = [self._q_value(features) for _, features in candidates]
        maximum = max(scores)
        exp_scores = [math.exp(score - maximum) for score in scores]
        denominator = sum(exp_scores)
        probabilities = [value / denominator for value in exp_scores]

        teacher_features = next(
            features
            for move, features in candidates
            if move == teacher_move
        )
        expected_features = [
            sum(
                probability * candidate_features[index]
                for probability, (_, candidate_features) in zip(
                    probabilities, candidates
                )
            )
            for index in range(len(teacher_features))
        ]

        updated_weights = [
            (weight * self.SUPERVISED_WEIGHT_DECAY)
            + learning_rate * (
                teacher_features[index] - expected_features[index]
            )
            for index, weight in enumerate(self.weights)
        ]
        self.weights = self._clamped_weights(updated_weights)

    def apply_supervised_move_set(
        self,
        candidates: list[tuple[Move, tuple[float, ...]]],
        teacher_moves: tuple[Move, ...],
        learning_rate: float,
    ) -> None:
        """Train toward the average feature vector of Stockfish's top moves."""
        if not candidates:
            raise ValueError("Cannot train on an empty candidate list")
        if learning_rate < 0.0 or learning_rate > 1.0:
            raise ValueError("learning_rate must be between 0 and 1")
        if not teacher_moves:
            raise ValueError("At least one Stockfish move is required")

        candidate_map = {
            move: features
            for move, features in candidates
        }
        valid_teacher_moves = [
            move for move in teacher_moves if move in candidate_map
        ]
        if not valid_teacher_moves:
            raise ValueError("Stockfish moves must be legal candidates")

        target_features = [
            sum(
                candidate_map[teacher_move][index]
                for teacher_move in valid_teacher_moves
            )
            / len(valid_teacher_moves)
            for index in range(len(next(iter(candidate_map.values()))))
        ]

        scores = [self._q_value(features) for _, features in candidates]
        maximum = max(scores)
        exp_scores = [math.exp(score - maximum) for score in scores]
        denominator = sum(exp_scores)
        probabilities = [value / denominator for value in exp_scores]
        expected_features = [
            sum(
                probability * candidate_features[index]
                for probability, (_, candidate_features) in zip(
                    probabilities, candidates
                )
            )
            for index in range(len(target_features))
        ]

        updated_weights = [
            weight * self.SUPERVISED_WEIGHT_DECAY
            + learning_rate * (
                target_features[index] - expected_features[index]
            )
            for index, weight in enumerate(self.weights)
        ]
        self.weights = self._clamped_weights(updated_weights)

    def _is_tactically_safe(
        self, board: Board, color: chess.Color, move: Move
    ) -> bool:
        next_board = board.copy(stack=True)
        next_board.push(move)

        if next_board.is_checkmate():
            return True

        king_square = next_board.king(color)
        if king_square is not None:
            enemy_checkers = next_board.attackers(not color, king_square)
            if enemy_checkers:
                return False

        moving_piece = board.piece_at(move.from_square)
        if moving_piece is None:
            return False

        if (
            moving_piece.piece_type == chess.KING
            and board.fullmove_number <= 12
            and not board.is_castling(move)
            and not next_board.is_check()
        ):
            return False

        if board.is_capture(move):
            capture_square = move.to_square
            if board.is_en_passant(move):
                capture_square = (
                    capture_square - 8
                    if moving_piece.color == chess.WHITE
                    else capture_square + 8
                )
            captured_piece = board.piece_at(capture_square)
            if captured_piece is not None:
                captured_value = (
                    self.feature_extractor.MATERIAL_VALUES[
                        captured_piece.piece_type
                    ]
                )
                moving_value = (
                    self.feature_extractor.MATERIAL_VALUES[
                        moving_piece.piece_type
                    ]
                )
                enemy_attackers = len(
                    next_board.attackers(not color, move.to_square)
                )
                own_defenders = len(
                    next_board.attackers(color, move.to_square)
                )
                if (
                    captured_value < moving_value
                    and enemy_attackers > own_defenders
                ):
                    return False

        for enemy_move in next_board.legal_moves:
            if not next_board.gives_check(enemy_move):
                continue
            opponent_board = next_board.copy(stack=True)
            opponent_board.push(enemy_move)
            if opponent_board.is_checkmate():
                return False

        return True

    def _clamped_weights(self, weights: list[float]) -> list[float]:
        return [
            max(
                -self.SUPERVISED_WEIGHT_LIMIT,
                min(self.SUPERVISED_WEIGHT_LIMIT, weight),
            )
            for index, weight in enumerate(weights)
        ]

    def _limit_supervised_weights(self) -> None:
        self.weights = self._clamped_weights(self.weights)

    def _q_value(self, features: tuple[float, ...]) -> float:
        return self._dot(self.weights, features)

    @staticmethod
    def _dot(weights: tuple[float, ...] | list[float], features: tuple[float, ...]) -> float:
        if len(weights) != len(features):
            raise ValueError("Weight and feature vector lengths do not match")
        return sum(weight * feature for weight, feature in zip(weights, features))

    def _update(
        self,
        features: tuple[float, ...],
        reward: float,
        next_value: float,
    ) -> None:
        target = reward + self.discount * next_value
        error = target - self._q_value(features)
        self.weights = [
            weight + self.learning_rate * error * feature
            for weight, feature in zip(self.weights, features)
        ]

    def _load_weights(self) -> None:
        if not self.weights_path.exists():
            return

        with self.weights_path.open("r", encoding="utf-8") as weights_file:
            saved = json.load(weights_file)

        if not isinstance(saved, dict):
            raise ValueError("Saved opening weights must be a JSON object")
        if saved.get("feature_names") != list(self.feature_extractor.FEATURE_NAMES):
            raise ValueError(
                "Saved opening weights are incompatible with the v7 feature order; "
                "train into a new weights file"
            )
        weights = saved.get("weights")
        if not isinstance(weights, list) or len(weights) != len(self.weights):
            raise ValueError("Saved opening weights have an invalid format")
        if not all(
            isinstance(weight, (int, float)) and not isinstance(weight, bool)
            for weight in weights
        ):
            raise ValueError("Saved opening weights must all be numeric")
        self.weights = [float(weight) for weight in weights]

    def save_weights(self) -> None:
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        with self.weights_path.open("w", encoding="utf-8") as weights_file:
            json.dump(
                {
                    "feature_names": list(self.feature_extractor.FEATURE_NAMES),
                    "weights": self.weights,
                },
                weights_file,
                indent=2,
            )
