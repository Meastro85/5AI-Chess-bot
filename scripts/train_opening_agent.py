import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import chess

from fiveaichess.agents.chess_agent import ChessAgent
from fiveaichess.agents.opening_phase_agent import OpeningTrainingExperience
from fiveaichess.utilities.example_utility import ExampleUtility


def _collect_games(
    games: int,
    max_plies: int,
    epsilon: float,
    learning_rate: float,
    discount: float,
    initial_weights: tuple[float, ...],
) -> tuple[list[OpeningTrainingExperience], list[str]]:
    with TemporaryDirectory() as temp_dir:
        weights_path = Path(temp_dir) / "worker_weights.json"
        agent = ChessAgent(ExampleUtility(), 1.0, opening_weights_path=weights_path)
        opening_agent = agent.opening_agent
        opening_agent.weights = list(initial_weights)
        opening_agent.configure_learning(
            enabled=True,
            exploration_rate=epsilon,
            learning_rate=learning_rate,
            discount=discount,
            defer_updates=True,
        )

        experiences = []
        results = []
        for _ in range(games):
            board = chess.Board()
            while (
                not board.is_game_over(claim_draw=True)
                and len(board.move_stack) < max_plies
            ):
                board.push(agent.calculate_move(board))

            outcome = board.outcome(claim_draw=True)
            result = outcome.result() if outcome is not None else "1/2-1/2"
            agent.finish_game(result)
            results.append(result)
            experiences.extend(opening_agent.drain_training_experiences())

        return experiences, results


def _split_batch(batch_games: int, workers: int) -> list[int]:
    worker_count = min(batch_games, workers)
    games_per_worker, extra_games = divmod(batch_games, worker_count)
    return [
        games_per_worker + (1 if index < extra_games else 0)
        for index in range(worker_count)
    ]


def train(
    games: int,
    max_plies: int,
    epsilon: float,
    learning_rate: float,
    discount: float,
    weights_path: Path,
    workers: int = 1,
    batch_size: int | None = None,
) -> None:
    if games < 1:
        raise ValueError("games must be at least 1")
    if max_plies < 1:
        raise ValueError("max_plies must be at least 1")
    if workers < 1:
        raise ValueError("workers must be at least 1")

    if batch_size is None:
        batch_size = workers * 4
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    learner = ChessAgent(
        ExampleUtility(), 1.0, opening_weights_path=weights_path
    ).opening_agent
    learner.configure_learning(
        enabled=True,
        exploration_rate=0.0,
        learning_rate=learning_rate,
        discount=discount,
    )

    games_completed = 0
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        while games_completed < games:
            batch_games = min(batch_size, games - games_completed)
            task_sizes = _split_batch(batch_games, workers)
            initial_weights = tuple(learner.weights)
            tasks = [
                (
                    task_size,
                    max_plies,
                    epsilon,
                    learning_rate,
                    discount,
                    initial_weights,
                )
                for task_size in task_sizes
            ]

            if executor is None:
                batch_results = [_collect_games(*tasks[0])]
            else:
                futures = [executor.submit(_collect_games, *task) for task in tasks]
                batch_results = [future.result() for future in futures]

            result_counts = Counter()
            for experiences, results in batch_results:
                result_counts.update(results)
                for experience in experiences:
                    learner.apply_training_experience(experience)

            games_completed += batch_games
            learner.save_weights()
            print(
                "Games {} / {}: {}".format(
                    games_completed,
                    games,
                    ", ".join(
                        "{} {}".format(result, count)
                        for result, count in sorted(result_counts.items())
                    ),
                )
            )
    finally:
        if executor is not None:
            executor.shutdown()

    print("Saved opening Q weights to {}".format(weights_path))


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train the opening agent by self-play")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--max-plies", type=int, default=250)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--discount", type=float, default=0.9)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Games per weight synchronization batch (default: 4 per worker)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=project_root / "opening_q_weights_v7.json",
    )
    args = parser.parse_args()

    if args.games < 1:
        parser.error("--games must be at least 1")
    if args.max_plies < 1:
        parser.error("--max-plies must be at least 1")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    train(
        args.games,
        args.max_plies,
        args.epsilon,
        args.learning_rate,
        args.discount,
        args.weights,
        args.workers,
        args.batch_size,
    )


if __name__ == "__main__":
    main()
