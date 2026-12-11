"""Wedstrijden spelen en uitslagen samenvatten (ticket 7: de meetlat).

De logica staat hier, zodat ze zonder Stockfish getest kan worden.
`scripts/play_match.py` is het opdrachtregel-omhulsel.
"""

import csv
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import chess
import chess.engine
import chess.pgn

MAX_PLIES = 200
DEFAULT_OPENING_PLIES = 4
N_BOOTSTRAP = 2000

# None is an accepted draw claim; a chess.Move continues the game.
MoveFunction = Callable[[chess.Board], chess.Move | None]


# ----------------------------------------------------------------- een partij
@dataclass
class GameResult:
    result: str  # "1-0", "0-1" of "1/2-1/2"
    score: float  # vanuit de bot: 1 winst, 0.5 remise, 0 verlies
    bot_white: bool
    plies: int
    truncated: bool  # afgebroken op MAX_PLIES (telt als remise)
    opening: list[chess.Move]  # de willekeurige openingszetten
    moves: list[chess.Move]  # alle zetten, inclusief de opening
    claimed_draw: bool = False


def random_opening(rng: random.Random, plies: int = DEFAULT_OPENING_PLIES) -> list[chess.Move]:
    """Een paar willekeurige zetten als startpositie (geen openingsboek).
    Herhaalt tot de stelling na de opening nog niet afgelopen is."""
    while True:
        board = chess.Board()
        moves = []
        for _ in range(plies):
            if board.is_game_over():
                break
            move = rng.choice(list(board.legal_moves))
            board.push(move)
            moves.append(move)
        if not board.is_game_over():
            return moves


def play_game(
    bot_move: MoveFunction,
    opponent_move: MoveFunction,
    bot_white: bool,
    opening: list[chess.Move] | None = None,
    max_plies: int = MAX_PLIES,
) -> GameResult:
    board = chess.Board()
    opening = list(opening or [])
    for move in opening:
        board.push(move)

    claimed_draw = False
    while not board.is_game_over() and len(board.move_stack) < max_plies:
        bot_to_move = (board.turn == chess.WHITE) == bot_white
        move = (bot_move if bot_to_move else opponent_move)(board)
        if move is None:
            if not board.can_claim_draw():
                who = "bot" if bot_to_move else "tegenstander"
                raise ValueError(f"Ongeldige remiseclaim van {who} in {board.fen()}")
            claimed_draw = True
            break
        if move not in board.legal_moves:
            who = "bot" if bot_to_move else "tegenstander"
            raise ValueError(f"Illegale zet van {who}: {move} in {board.fen()}")
        board.push(move)

    over = board.is_game_over()
    if claimed_draw or not over:
        result = "1/2-1/2"
    else:
        result = board.result()
    if result == "1/2-1/2":
        score = 0.5
    elif (result == "1-0") == bot_white:
        score = 1.0
    else:
        score = 0.0
    return GameResult(
        result=result,
        score=score,
        bot_white=bot_white,
        plies=len(board.move_stack),
        truncated=not over and not claimed_draw,
        opening=opening,
        moves=list(board.move_stack),
        claimed_draw=claimed_draw,
    )


def run_match(
    bot_move: MoveFunction,
    opponent_move: MoveFunction,
    games: int,
    seed: int = 1,
    opening_plies: int = DEFAULT_OPENING_PLIES,
    max_plies: int = MAX_PLIES,
    on_new_game: Callable[[int], None] | None = None,
    on_game_done: Callable[[int, GameResult], None] | None = None,
    ids: Iterable[int] | None = None,
) -> list[GameResult]:
    """Speel `games` partijen. Gepaarde openingen: partij 2k en 2k+1 hebben
    dezelfde willekeurige opening met omgewisselde kleuren. Met `ids` speel je
    alleen die partijnummers (voor parallelle uitvoering); `games` wordt dan genegeerd."""
    results = []
    for i in (range(games) if ids is None else ids):
        pair = i // 2
        opening = random_opening(random.Random(f"{seed}-{pair}"), opening_plies)
        if on_new_game is not None:
            on_new_game(i)
        game = play_game(bot_move, opponent_move, bot_white=(i % 2 == 0),
                         opening=opening, max_plies=max_plies)
        results.append(game)
        if on_game_done is not None:
            on_game_done(i, game)
    return results


# -------------------------------------------------------------- samenvatting
@dataclass
class Summary:
    games: int
    wins: int
    draws: int
    losses: int
    score: float  # (winst + remise / 2) / partijen
    low: float  # ondergrens 95%-interval
    high: float  # bovengrens 95%-interval


def summarize(scores: list[float], n_boot: int = N_BOOTSTRAP, seed: int = 0) -> Summary:
    """Score met bootstrap-interval over de partijen (95%)."""
    n = len(scores)
    if n == 0:
        raise ValueError("Geen partijen om samen te vatten")
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(scores, k=n)) / n for _ in range(n_boot))
    low = means[int(0.025 * n_boot)]
    high = means[min(n_boot - 1, int(0.975 * n_boot))]
    return Summary(
        games=n,
        wins=sum(1 for s in scores if s == 1.0),
        draws=sum(1 for s in scores if s == 0.5),
        losses=sum(1 for s in scores if s == 0.0),
        score=sum(scores) / n,
        low=low,
        high=high,
    )


def break_even_level(summaries: dict[int, Summary]) -> int | None:
    """Hoogste Skill Level waar de bot minstens 50% haalt (None als nergens)."""
    levels = [level for level, s in summaries.items() if s.score >= 0.5]
    return max(levels) if levels else None


# ------------------------------------------------------------------ spelers
class StockfishPlayer:
    """Stockfish (of een andere UCI-engine) met een Skill Level."""

    def __init__(self, command: str | list[str], skill: int, move_time: float):
        self.engine = chess.engine.SimpleEngine.popen_uci(command)
        self.engine.configure({"Skill Level": skill})
        self.skill = skill
        self.limit = chess.engine.Limit(time=move_time)
        self.name = self.engine.id.get("name", "onbekend")  # engineversie voor het logboek
        self._game = None

    def new_game(self, game_id: int) -> None:
        self._game = game_id  # een andere waarde laat python-chess 'ucinewgame' sturen

    def move(self, board: chess.Board) -> chess.Move:
        return self.engine.play(board, self.limit, game=self._game).move

    def action(self, board: chess.Board) -> chess.Move | None:
        if board.can_claim_draw():
            info = self.engine.analyse(board, self.limit, game=self._game)
            score = info.get("score")
            relative_score = (
                score.pov(board.turn).score(mate_score=100_000)
                if score is not None
                else None
            )
            if relative_score is not None and relative_score <= 0:
                return None
        return self.move(board)

    def close(self) -> None:
        self.engine.quit()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def bot_move_function(agent, move_time: float) -> MoveFunction:
    """Laat de agent met een vaste denktijd zoeken (via 'movetime' in ms)."""
    return lambda board: agent.calculate_move(board, {"movetime": int(move_time * 1000)})


def bot_action_function(agent, move_time: float) -> MoveFunction:
    """Laat de agent kiezen tussen een zet en een claimbare remise."""
    constraints = lambda: {"movetime": int(move_time * 1000)}

    def choose_action(board: chess.Board) -> chess.Move | None:
        calculate_action = getattr(agent, "calculate_action", None)
        if callable(calculate_action):
            return calculate_action(board, constraints())
        return agent.calculate_move(board, constraints())

    return choose_action


def random_player(rng: random.Random) -> MoveFunction:
    return lambda board: rng.choice(list(board.legal_moves))


# ------------------------------------------------------------ PGN en logboek
def to_pgn(game: GameResult, white: str, black: str, round_no: int,
           extra: dict[str, str] | None = None) -> chess.pgn.Game:
    pgn = chess.pgn.Game()
    pgn.headers["Event"] = "ChessAgent meetlat"
    pgn.headers["Round"] = str(round_no)
    pgn.headers["White"] = white
    pgn.headers["Black"] = black
    pgn.headers["Result"] = game.result
    if game.claimed_draw:
        pgn.headers["Termination"] = "draw claimed"
    elif game.truncated:
        pgn.headers["Termination"] = f"afgebroken na {game.plies} plies (remise)"
    for key, value in (extra or {}).items():
        pgn.headers[key] = value

    node = pgn
    for i, move in enumerate(game.moves):
        node = node.add_variation(move)
        if i == len(game.opening) - 1:
            node.comment = "einde willekeurige opening"
    return pgn


CSV_FIELDS = [
    "datum", "label", "engine", "skill", "partijen", "winst", "remise", "verlies",
    "score", "interval_laag", "interval_hoog", "afgebroken", "gem_plies",
    "bot_tijd", "bot_vaste_diepte", "bot_max_diepte", "sf_tijd", "seed", "opening_plies",
]


def append_results_csv(path: str | Path, row: dict) -> None:
    """Voeg een rij toe aan het logboek (kop wordt eenmalig geschreven)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})


def now_stamp() -> str:
    return datetime.now().isoformat(timespec="seconds")
