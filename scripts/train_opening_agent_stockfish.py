import argparse
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine

from fiveaichess.agents.chess_agent import ChessAgent
from fiveaichess.utilities.example_utility import ExampleUtility


def build_position(rng: random.Random, max_ply: int) -> chess.Board:
    for _ in range(100):
        board = chess.Board()
        ply_count = rng.randint(0, max_ply)
        for _ in range(ply_count):
            if board.is_game_over(claim_draw=True):
                break
            board.push(rng.choice(list(board.legal_moves)))

        if board.fullmove_number <= 12 and not board.is_game_over(claim_draw=True):
            return board

    raise RuntimeError("Could not generate a non-terminal opening position")


def build_policy_position(
    rng: random.Random,
    max_ply: int,
    learner: ChessAgent,
    rollout_epsilon: float,
) -> chess.Board:
    board = chess.Board()
    ply_count = rng.randint(0, max_ply)
    for _ in range(ply_count):
        if board.is_game_over(claim_draw=True):
            break
        if rng.random() < rollout_epsilon:
            move = rng.choice(list(board.legal_moves))
        else:
            move = learner.calculate_move(board)
        board.push(move)
    return board


def _collect_stockfish_labels(
    stockfish_path: str,
    position_count: int,
    max_ply: int,
    engine_time: float,
    engine_depth: int | None,
    seed: int,
    initial_weights: tuple[float, ...],
    rollout_epsilon: float,
    top_moves: int,
) -> tuple[list[tuple[str, tuple[str, ...]]], int]:
    rng = random.Random(seed)
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    learner = ChessAgent(
        ExampleUtility(),
        1.0,
        opening_weights_path=None,
    )
    learner.opening_agent.weights = list(initial_weights)
    labels: list[tuple[str, tuple[str, ...]]] = []
    label_cache: dict[str, tuple[str, ...]] = {}
    skipped = 0
    try:
        limit = (
            chess.engine.Limit(depth=engine_depth)
            if engine_depth is not None
            else chess.engine.Limit(time=engine_time)
        )
        while len(labels) < position_count:
            board = build_policy_position(
                rng,
                max_ply,
                learner,
                rollout_epsilon,
            )
            if board.fullmove_number > 12 or board.is_game_over(claim_draw=True):
                skipped += 1
                continue
            fen = board.fen()
            cached_moves = label_cache.get(fen)
            if cached_moves is not None:
                labels.append((fen, cached_moves))
                continue
            analyses = engine.analyse(board, limit, multipv=top_moves)
            teacher_moves = tuple(
                move.uci()
                for info in analyses
                if info.get("pv")
                for move in (info["pv"][0],)
            )
            if not teacher_moves:
                skipped += 1
                continue
            label_cache[fen] = teacher_moves
            labels.append((fen, teacher_moves))
    finally:
        engine.quit()
    return labels, skipped


def train(
    stockfish_path: str,
    positions: int,
    max_ply: int,
    engine_time: float,
    engine_depth: int | None,
    learning_rate: float,
    weights_path: Path,
    seed: int,
    save_every: int,
    workers: int = 1,
    batch_size: int | None = None,
    rollout_epsilon: float = 0.25,
    top_moves: int = 3,
) -> None:
    if positions < 1:
        raise ValueError("positions must be at least 1")
    if max_ply < 0:
        raise ValueError("max-ply must be at least 0")
    if engine_time < 0.0:
        raise ValueError("engine-time must be at least 0")
    if engine_depth is not None and engine_depth < 1:
        raise ValueError("engine-depth must be at least 1")
    if not 0.0 <= learning_rate <= 1.0:
        raise ValueError("learning-rate must be between 0 and 1")
    if save_every < 1:
        raise ValueError("save-every must be at least 1")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch-size must be at least 1")
    if not 0.0 <= rollout_epsilon <= 1.0:
        raise ValueError("rollout-epsilon must be between 0 and 1")
    if top_moves < 1:
        raise ValueError("top-moves must be at least 1")
    if batch_size is None:
        batch_size = max(workers * 10, 10)

    rng = random.Random(seed)
    learner = ChessAgent(
        ExampleUtility(), 1.0, opening_weights_path=weights_path
    ).opening_agent

    matches = 0
    valid_positions = 0
    skipped_positions = 0
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        while valid_positions < positions:
            batch_positions = min(batch_size, positions - valid_positions)
            worker_count = min(batch_positions, workers)
            per_worker, extra = divmod(batch_positions, worker_count)
            task_sizes = [
                per_worker + (1 if index < extra else 0)
                for index in range(worker_count)
            ]

            tasks = [
                (
                    stockfish_path,
                    task_size,
                    max_ply,
                    engine_time,
                    engine_depth,
                    rng.randint(0, 2**32 - 1),
                    tuple(learner.weights),
                    rollout_epsilon,
                    top_moves,
                )
                for task_size in task_sizes
            ]
            if executor is None:
                batch_results = [_collect_stockfish_labels(*tasks[0])]
            else:
                futures = [
                    executor.submit(_collect_stockfish_labels, *task)
                    for task in tasks
                ]
                batch_results = [future.result() for future in futures]

            for labels, skipped in batch_results:
                skipped_positions += skipped
                for fen, teacher_ucis in labels:
                    board = chess.Board(fen)
                    teacher_moves = tuple(
                        chess.Move.from_uci(teacher_uci)
                        for teacher_uci in teacher_ucis
                        if chess.Move.from_uci(teacher_uci) in board.legal_moves
                    )
                    if not teacher_moves:
                        skipped_positions += 1
                        continue

                    candidates = [
                        (
                            move,
                            tuple(
                                learner.feature_extractor.extract_features(
                                    board, board.turn, move
                                )
                            ),
                        )
                        for move in board.legal_moves
                    ]
                    learner.apply_supervised_move_set(
                        candidates,
                        teacher_moves,
                        learning_rate,
                    )

                    policy_move = max(
                        candidates,
                        key=lambda candidate: learner._q_value(candidate[1]),
                    )[0]
                    matches += int(policy_move in teacher_moves)
                    valid_positions += 1

            if valid_positions % save_every == 0 or valid_positions >= positions:
                learner.save_weights()
                print(
                    "Positions {} / {}: teacher-match {:.1f}%".format(
                        valid_positions,
                        positions,
                        100.0 * matches / valid_positions,
                    )
                )
    finally:
        if executor is not None:
            executor.shutdown()

    if skipped_positions:
        print("Skipped {} terminal or unresolved positions".format(skipped_positions))
    print("Saved supervised opening weights to {}".format(weights_path))


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Train the opening agent with Stockfish teacher moves"
    )
    parser.add_argument(
        "--stockfish",
        default=os.getenv("UCI_ENGINE_PATH"),
        help="Stockfish executable; defaults to UCI_ENGINE_PATH",
    )
    parser.add_argument("--positions", type=int, default=1000)
    parser.add_argument(
        "--max-ply",
        type=int,
        default=12,
        help="Maximum random opening-ply position offset",
    )
    parser.add_argument(
        "--engine-time",
        type=float,
        default=0.02,
        help="Seconds per Stockfish move",
    )
    parser.add_argument(
        "--engine-depth",
        type=int,
        default=None,
        help="Stockfish search depth; overrides engine-time",
    )
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--rollout-epsilon", type=float, default=0.25)
    parser.add_argument("--top-moves", type=int, default=1)
    parser.add_argument(
        "--weights",
        type=Path,
        default=project_root / "opening_q_weights_v7_stockfish.json",
    )
    args = parser.parse_args()

    if not args.stockfish:
        parser.error(
            "provide --stockfish or set UCI_ENGINE_PATH"
        )
    if args.positions < 1:
        parser.error("--positions must be at least 1")
    if args.max_ply < 0:
        parser.error("--max-ply must be at least 0")
    if args.engine_time < 0:
        parser.error("--engine-time must be at least 0")
    if args.engine_depth is not None and args.engine_depth < 1:
        parser.error("--engine-depth must be at least 1")
    if not 0.0 <= args.learning_rate <= 1.0:
        parser.error("--learning-rate must be between 0 and 1")
    if args.save_every < 1:
        parser.error("--save-every must be at least 1")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if not 0.0 <= args.rollout_epsilon <= 1.0:
        parser.error("--rollout-epsilon must be between 0 and 1")
    if args.top_moves < 1:
        parser.error("--top-moves must be at least 1")

    train(
        args.stockfish,
        args.positions,
        args.max_ply,
        args.engine_time,
        args.engine_depth,
        args.learning_rate,
        args.weights,
        args.seed,
        args.save_every,
        args.workers,
        args.batch_size,
        args.rollout_epsilon,
        args.top_moves,
    )


if __name__ == "__main__":
    main()
