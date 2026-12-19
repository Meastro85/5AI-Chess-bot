"""Wedstrijden spelen en uitslagen samenvatten (ticket 7: de meetlat).

De logica staat hier, zodat ze zonder Stockfish getest kan worden.
`scripts/match/play_match.py` is het opdrachtregel-omhulsel.
"""

import csv
import random
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import chess
import chess.engine
import chess.pgn

from fiveaichess.heuristics import config as heuristics_config
from fiveaichess.heuristics.endgame import phase_value
from fiveaichess.heuristics.opening import is_opening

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
    time_forfeit: bool = False  # een speler ging door zijn vlag (echte klok)
    clock_left: dict = field(default_factory=dict)  # resterende tijd (s) per kleur na de partij


# ------------------------------------------------------------------- de klok
class Clock:
    """Echte schaakklok: elke kant start met `base` seconden en krijgt `increment`
    seconden bij na elke zet. De werkelijk verbruikte (wandklok)tijd wordt
    afgetrokken; wie onder nul gaat, verliest op tijd."""

    def __init__(self, base: float, increment: float = 0.0):
        if base <= 0 or increment < 0:
            raise ValueError("klok: basistijd moet > 0 zijn en increment >= 0")
        self.base = base
        self.increment = increment
        self.remaining = {chess.WHITE: base, chess.BLACK: base}

    @classmethod
    def parse(cls, text: str) -> "Clock":
        """'180+2' = 180 s + 2 s per zet; '60' = 60 s zonder increment."""
        base, _, inc = text.partition("+")
        return cls(float(base), float(inc or 0))

    def reset(self) -> None:
        self.remaining = {chess.WHITE: self.base, chess.BLACK: self.base}

    def spend(self, color: bool, seconds: float) -> bool:
        """Trek de bedenktijd af; False als de vlag gevallen is (dan geen increment)."""
        self.remaining[color] -= seconds
        if self.remaining[color] < 0:
            return False
        self.remaining[color] += self.increment
        return True

    def uci_constraints(self) -> dict[str, int]:
        """Zoals UCI 'go wtime .. btime .. winc .. binc ..' (milliseconden)."""
        inc = int(self.increment * 1000)
        return {"wtime": max(0, int(self.remaining[chess.WHITE] * 1000)),
                "btime": max(0, int(self.remaining[chess.BLACK] * 1000)),
                "winc": inc, "binc": inc}

    def engine_limit(self) -> chess.engine.Limit:
        return chess.engine.Limit(white_clock=max(0.001, self.remaining[chess.WHITE]),
                                  black_clock=max(0.001, self.remaining[chess.BLACK]),
                                  white_inc=self.increment, black_inc=self.increment)

    def label(self) -> str:
        return f"{self.base:g}+{self.increment:g}"


def game_phase(board: chess.Board) -> str:
    """'opening', 'middenspel' of 'eindspel', met dezelfde grenzen als de bot:
    opening zolang is_opening; eindspel zodra de evaluatie voor minstens de helft
    eindspel is (fasewaarde onder het midden van EG_BLEND_FROM..EG_BLEND_TO)."""
    if is_opening(board):
        return "opening"
    middle = (heuristics_config.EG_BLEND_FROM + heuristics_config.EG_BLEND_TO) / 2
    return "eindspel" if phase_value(board) <= middle else "middenspel"


PHASES = ("opening", "middenspel", "eindspel")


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
    clock: Clock | None = None,
) -> GameResult:
    """Met `clock` speelt de partij tegen een echte klok: de bedenktijd van elke zet
    wordt gemeten en afgetrokken, wie door zijn vlag gaat verliest (of remise als de
    tegenstander geen matmateriaal heeft). De willekeurige opening kost geen tijd."""
    board = chess.Board()
    if clock is not None:
        clock.reset()
    opening = list(opening or [])
    for move in opening:
        board.push(move)

    claimed_draw = False
    flagged: bool | None = None  # kleur die door de vlag ging
    while not board.is_game_over() and len(board.move_stack) < max_plies:
        bot_to_move = (board.turn == chess.WHITE) == bot_white
        t0 = time.perf_counter()
        move = (bot_move if bot_to_move else opponent_move)(board)
        if clock is not None and not clock.spend(board.turn, time.perf_counter() - t0):
            flagged = board.turn
            break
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
    if flagged is not None:
        over = True
        if board.has_insufficient_material(not flagged):
            result = "1/2-1/2"  # de tegenstander kan toch niet meer winnen
        else:
            result = "0-1" if flagged == chess.WHITE else "1-0"
    elif claimed_draw or not over:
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
        time_forfeit=flagged is not None,
        clock_left=dict(clock.remaining) if clock is not None else {},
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
    clock: Clock | None = None,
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
                         opening=opening, max_plies=max_plies, clock=clock)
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

    def __init__(self, command: str | list[str], skill: int, move_time: float, clock: Clock | None = None):
        """Met `clock` krijgt Stockfish zijn resterende kloktijd (wtime/btime) en verdeelt hij die zelf;
        anders denkt hij `move_time` seconden per zet."""
        self.engine = chess.engine.SimpleEngine.popen_uci(command)
        self.engine.configure({"Skill Level": skill})
        self.skill = skill
        self.clock = clock
        self._fixed_limit = chess.engine.Limit(time=move_time)
        self.name = self.engine.id.get("name", "onbekend")  # engineversie voor het logboek
        self._game = None

    @property
    def limit(self) -> chess.engine.Limit:
        return self.clock.engine_limit() if self.clock is not None else self._fixed_limit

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


def bot_action_function(agent, move_time: float, clock: Clock | None = None) -> MoveFunction:
    """Laat de agent kiezen tussen een zet en een claimbare remise.
    Met `clock` krijgt de agent zijn echte resterende tijd (wtime/btime/winc/binc)
    en verdeelt hij die zelf; anders een vaste denktijd per zet (movetime)."""
    if clock is not None:
        constraints = clock.uci_constraints
    else:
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
           extra: dict[str, str] | None = None,
           comments: dict[int, str] | None = None) -> chess.pgn.Game:
    """`comments`: commentaar per ply-index in game.moves (bv. de zoekdiepte van de bot)."""
    pgn = chess.pgn.Game()
    pgn.headers["Event"] = "ChessAgent meetlat"
    pgn.headers["Round"] = str(round_no)
    pgn.headers["White"] = white
    pgn.headers["Black"] = black
    pgn.headers["Result"] = game.result
    if game.time_forfeit:
        pgn.headers["Termination"] = "time forfeit"
    elif game.claimed_draw:
        pgn.headers["Termination"] = "draw claimed"
    elif game.truncated:
        pgn.headers["Termination"] = f"afgebroken na {game.plies} plies (remise)"
    for key, value in (extra or {}).items():
        pgn.headers[key] = value

    node = pgn
    for i, move in enumerate(game.moves):
        node = node.add_variation(move)
        notes = []
        if i == len(game.opening) - 1:
            notes.append("einde willekeurige opening")
        if comments and i in comments:
            notes.append(comments[i])
        if notes:
            node.comment = "; ".join(notes)
    return pgn


CSV_FIELDS = [
    "datum", "label", "engine", "skill", "partijen", "winst", "remise", "verlies",
    "score", "interval_laag", "interval_hoog", "afgebroken", "gem_plies",
    "bot_tijd", "bot_vaste_diepte", "bot_max_diepte", "sf_tijd", "seed", "opening_plies",
    "klok", "tijdverlies_bot", "tijdverlies_sf",
    "min_diepte_opening", "gem_diepte_opening", "min_diepte_middenspel", "gem_diepte_middenspel",
    "min_diepte_eindspel", "gem_diepte_eindspel",
]


def append_results_csv(path: str | Path, row: dict) -> None:
    """Voeg een rij toe aan het logboek (kop wordt eenmalig geschreven)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    if not is_new:  # ouder logboek zonder de nieuwe kolommen: herschrijf het één keer met de volledige kop
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            header, old_rows = reader.fieldnames or [], list(reader)
        if header != CSV_FIELDS and set(header) <= set(CSV_FIELDS):
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writeheader()
                for old in old_rows:
                    writer.writerow({k: old.get(k, "") for k in CSV_FIELDS})
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})


def now_stamp() -> str:
    return datetime.now().isoformat(timespec="seconds")
