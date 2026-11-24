import random
import unittest

import chess

from features.opening_phase_feature_extractor import OpeningPhaseFeatureExtractor
from fiveaichess.agents.opening_phase_agent import OpeningPhaseAgent
from fiveaichess.utilities.example_utility import ExampleUtility
from scripts.train_opening_agent_stockfish import build_position


class OpeningPhaseFeatureExtractorTests(unittest.TestCase):
    def setUp(self):
        self.extractor = OpeningPhaseFeatureExtractor()

    def test_v7_schema_and_starting_vector(self):
        board = chess.Board()
        features = self.extractor.extract_features(
            board,
            chess.WHITE,
            chess.Move.from_uci("g1f3"),
        )

        self.assertEqual(len(features), 13)
        self.assertEqual(len(features), len(self.extractor.FEATURE_NAMES))
        self.assertEqual(
            self.extractor.FEATURE_NAMES,
            (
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
            ),
        )

    def test_capture_scores_captured_material(self):
        board = chess.Board("k7/8/8/3q4/8/8/3R4/7K w - - 0 1")
        features = self.extractor.extract_features(
            board,
            chess.WHITE,
            chess.Move.from_uci("d2d5"),
        )

        self.assertEqual(features[0], 1.0)

    def test_hanging_rook_is_normalized_by_material(self):
        board = chess.Board("k7/8/8/2n5/8/8/3R4/7K w - - 0 1")
        features = self.extractor.extract_features(
            board,
            chess.WHITE,
            chess.Move.from_uci("d2d3"),
        )

        self.assertAlmostEqual(features[1], 5.0 / 9.0)

    def test_check_and_mate_threat_feature(self):
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        mate = self.extractor.extract_features(
            board,
            chess.WHITE,
            chess.Move.from_uci("f7f8"),
        )
        check = self.extractor.extract_features(
            board,
            chess.WHITE,
            chess.Move.from_uci("f7g7"),
        )

        self.assertEqual(mate[2], 1.0)
        self.assertIn(check[2], (0.5, 1.0))

    def test_starting_king_is_central_but_castled_is_safe(self):
        board = chess.Board()
        starting = self.extractor.extract_features(
            board,
            chess.WHITE,
            chess.Move.from_uci("e2e4"),
        )
        self.assertGreaterEqual(starting[3], -1.0)
        self.assertLessEqual(starting[3], 1.0)

        board.push_uci("e2e4")
        board.push_uci("e7e5")
        board.push_uci("g1f3")
        board.push_uci("b8c6")
        board.push_uci("f1c4")
        board.push_uci("g8f6")
        board.push_uci("e1g1")
        castled = self.extractor.extract_features(
            board,
            chess.BLACK,
            chess.Move.from_uci("d7d6"),
        )
        self.assertGreaterEqual(castled[3], -1.0)
        self.assertLessEqual(castled[3], 1.0)

    def test_exact_piece_identity_is_tracked_for_repeated_move(self):
        board = chess.Board()
        board.push_uci("g1f3")
        board.push_uci("g8f6")

        repeated = self.extractor.extract_features(
            board,
            chess.WHITE,
            chess.Move.from_uci("f3g1"),
        )
        fresh = self.extractor.extract_features(
            board,
            chess.WHITE,
            chess.Move.from_uci("b1c3"),
        )
        self.assertEqual(repeated[4], 1.0)
        self.assertEqual(fresh[4], 0.0)

    def test_developed_minors_are_normalized_by_three(self):
        board = chess.Board()
        board.push_uci("g1f3")
        board.push_uci("g8f6")
        board.push_uci("e2e4")
        board.push_uci("e7e6")
        board.push_uci("b1c3")

        features = self.extractor.extract_features(
            board,
            chess.BLACK,
            chess.Move.from_uci("f8c5"),
        )
        self.assertAlmostEqual(features[5], 2.0 / 3.0)

    def test_central_control_prefers_center_over_edge(self):
        board = chess.Board()
        central = self.extractor.extract_features(
            board,
            chess.WHITE,
            chess.Move.from_uci("e2e4"),
        )
        edge = self.extractor.extract_features(
            board,
            chess.WHITE,
            chess.Move.from_uci("a2a4"),
        )
        self.assertGreater(central[7], edge[7])

    def test_exposed_bishop_retreat_scores_above_bf4(self):
        board = chess.Board(
            "rnbqkb1r/pp2pppp/2p2n2/1B6/3Pp3/2N5/"
            "PPP2PPP/R1BQK1NR w KQkq - 0 5"
        )
        be2 = self.extractor.extract_features(
            board,
            chess.WHITE,
            chess.Move.from_uci("b5e2"),
        )
        bf4 = self.extractor.extract_features(
            board,
            chess.WHITE,
            chess.Move.from_uci("c1f4"),
        )

        self.assertGreater(be2[12], bf4[12])

    def test_castling_status_is_discrete(self):
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("e7e5")
        board.push_uci("g1f3")
        board.push_uci("b8c6")
        board.push_uci("f1c4")
        board.push_uci("g8f6")

        features = self.extractor.extract_features(
            board,
            chess.WHITE,
            chess.Move.from_uci("e1g1"),
        )
        self.assertEqual(features[10], 1.0)

    def test_generated_position_is_non_terminal_opening(self):
        board = build_position(random.Random(123), 12)

        self.assertFalse(board.is_game_over(claim_draw=True))
        self.assertLessEqual(board.fullmove_number, 12)

    def test_supervised_move_updates_weights_toward_teacher(self):
        agent = OpeningPhaseAgent(ExampleUtility(), 1.0)
        candidates = [
            (
                chess.Move.from_uci("g1f3"),
                tuple([0.0] * 5 + [1.0] + [0.0] * 7),
            ),
            (
                chess.Move.from_uci("e2e4"),
                tuple([0.0] * 7 + [1.0] + [0.0] * 5),
            ),
        ]
        initial = list(agent.weights)

        agent.apply_supervised_move(
            candidates,
            chess.Move.from_uci("e2e4"),
            0.1,
        )

        self.assertNotEqual(agent.weights, initial)

    def test_supervised_weights_are_bounded(self):
        agent = OpeningPhaseAgent(ExampleUtility(), 1.0)
        agent.weights = [100.0, -100.0] + [0.0] * 10

        agent._limit_supervised_weights()

        self.assertEqual(max(agent.weights), 2.0)
        self.assertEqual(min(agent.weights), -2.0)


    def test_supervised_move_set_updates_toward_average_teacher(self):
        agent = OpeningPhaseAgent(ExampleUtility(), 1.0)
        candidates = [
            (
                chess.Move.from_uci("g1f3"),
                tuple([0.0] * 5 + [1.0] + [0.0] * 7),
            ),
            (
                chess.Move.from_uci("e2e4"),
                tuple([0.0] * 7 + [1.0] + [0.0] * 5),
            ),
            (
                chess.Move.from_uci("d2d4"),
                tuple([0.0] * 7 + [0.5] + [0.0] * 5),
            ),
        ]
        initial = list(agent.weights)

        agent.apply_supervised_move_set(
            candidates,
            (
                chess.Move.from_uci("e2e4"),
                chess.Move.from_uci("d2d4"),
            ),
            0.1,
        )

        self.assertNotEqual(agent.weights, initial)

    def test_tactical_gate_accepts_delivered_mate(self):
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        agent = OpeningPhaseAgent(ExampleUtility(), 1.0)

        queen_mate = chess.Move.from_uci("f7f8")
        self.assertTrue(
            agent._is_tactically_safe(board, chess.WHITE, queen_mate)
        )

    def test_tactical_gate_rejects_early_unguarded_king_move(self):
        board = chess.Board(
            "rn2kbnr/pp2qppp/3p4/1b6/8/2P2P2/P1P2P1P/"
            "R2QK1R1 w Qkq - 2 11"
        )
        agent = OpeningPhaseAgent(ExampleUtility(), 1.0)

        king_move = chess.Move.from_uci("e1d2")
        self.assertFalse(
            agent._is_tactically_safe(board, chess.WHITE, king_move)
        )


if __name__ == "__main__":
    unittest.main()
