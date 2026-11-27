import random
import time

import chess
from chess import Board, Move

from fiveaichess.agents.agent import Agent
from fiveaichess.utilities.utility import Utility

MATE_SCORE = 10_000  # veel groter dan elke materiaalwaarde
DEFAULT_DEPTH = 2
MIN_DEPTH, MAX_DEPTH = 1, 8
MAX_QUIESCENCE_DEPTH = 8 # diepte van de quiescence search
SAFETY_MARGIN = 0.05  # seconden die we niet opmaken
MIN_BUDGET = 0.05  # minimale denktijd per zet (seconden)

# Waarden alleen voor de zetordening (koning als aanvaller = duurste)
ORDER_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}


class SearchTimeout(Exception):
    """De denktijd is op tijdens een zoekdiepte."""


class ChessAgent(Agent):
    """Minimax met alpha-beta, zetordening, willekeur bij gelijke zetten en
    (optioneel) iteratieve verdieping met tijdslimiet.

    Scores zijn altijd vanuit wit gezien (Utility.board_value):
    wit kiest het maximum, zwart het minimum.

    timed=False: vaste diepte `depth` (herhaalbaar, voor tests en experimenten).
    timed=True:  zoekt diepte 1, 2, 3, ... tot de tijd op is of `depth`
                 (dan de maximale diepte) bereikt is.
    """

    name = "ChessAgent"
    author = "Simon & Vincent"

    def __init__(
        self,
        utility: Utility,
        time_limit_move: float,
        depth: int = DEFAULT_DEPTH,
        seed: int | None = None,
        timed: bool = False,
        use_quiescence: bool = False,
    ):
        super().__init__(utility, time_limit_move)
        self.depth = self._clamp_depth(depth)
        self.timed = timed
        self.rng = random.Random(seed)  # vaste seed = herhaalbare keuzes
        self.nodes = 0  # aantal minimax-aanroepen in de laatste calculate_move
        self.last_depth = 0  # laatst volledig afgewerkte diepte
        self._deadline: float | None = None
        # per instantie, zodat de standaardwaarde de ingestelde diepte is
        self.option_definitions = {
            "Depth": {
                "type": "spin",
                "default": self.depth,
                "min": MIN_DEPTH,
                "max": MAX_DEPTH,
            },
        }
        self.use_quiescence = use_quiescence

    # ------------------------------------------------------------------ root
    def calculate_move(self, board: Board, constraints: dict[str, int] = {}) -> Move:
        if not any(board.legal_moves):
            raise ValueError("Cannot calculate a move when the board has no legal moves")

        # We werken op een kopie: een time-out midden in de zoekboom mag het
        # bord van de aanroeper nooit in een tussentoestand achterlaten.
        board = board.copy(stack=False)
        self.nodes = 0

        if "depth" in constraints:  # 'go depth N': vaste diepte, geen klok
            depth = self._clamp_depth(constraints["depth"])
            self.last_depth = depth
            return self._search_root(board, depth)[0]

        if not self.timed:
            self.last_depth = self.depth
            return self._search_root(board, self.depth)[0]

        return self._iterative_deepening(
            board, self.depth, self._time_budget(board, constraints)
        )

    def _iterative_deepening(
        self, board: Board, max_depth: int, budget: float | None
    ) -> Move:
        """Zoek diepte 1, 2, ... en bewaar de beste zet van de laatste volledig
        afgewerkte diepte. budget=None betekent geen tijdslimiet."""
        start = time.perf_counter()
        deadline = None if budget is None else start + budget

        best_move: Move | None = None
        self.last_depth = 0

        for depth in range(1, max_depth + 1):
            # Diepte 1 moet altijd klaarkomen, zodat er altijd een zet is.
            self._deadline = deadline if depth > 1 else None
            try:
                move, score = self._search_root(board, depth, first_move=best_move)
            except SearchTimeout:
                break  # onvolledige diepte wordt weggegooid
            finally:
                self._deadline = None

            best_move = move
            self.last_depth = depth

            if abs(score) >= MATE_SCORE:
                break  # gedwongen mat gevonden, dieper zoeken verandert niets
            if budget is not None and time.perf_counter() - start > budget * 0.5:
                break  # een volgende diepte kost een veelvoud: zou toch afbreken

        return best_move

    def _search_root(
        self, board: Board, depth: int, first_move: Move | None = None
    ) -> tuple[Move, float]:
        """Beste zet en score op een vaste diepte. `first_move` (de beste zet
        van de vorige diepte) wordt als eerste bekeken."""
        moves = self._ordered_moves(board)
        if first_move in moves:
            moves.remove(first_move)
            moves.insert(0, first_move)

        maximizing = board.turn == chess.WHITE
        best_move = moves[0]
        best_score = float("-inf") if maximizing else float("inf")
        alpha, beta = float("-inf"), float("inf")

        for move in moves:
            board.push(move)
            score = self.minimax(board, depth - 1, alpha, beta)
            board.pop()

            if maximizing and score > best_score:
                best_move, best_score = move, score
                alpha = max(alpha, score)
            elif not maximizing and score < best_score:
                best_move, best_score = move, score
                beta = min(beta, score)

        return best_move, best_score

    def _capture_moves(self, board: Board) -> list[Move]:
        """Alle legale zetten die een stuk slaan, in willekeurige volgorde."""
        moves = [move for move in board.legal_moves if board.is_capture(move)]
        moves.sort(key=lambda move: -self._capture_score(board, move))
        return moves

    def _quiescence(self, board: Board, alpha: float, beta: float, depth: int) -> float:
        self._tick()

        if(board.is_checkmate()):
            return -MATE_SCORE

        stand_pat = self.utility.board_value(board)
        if board.turn == chess.BLACK:
            stand_pat = -stand_pat

        if stand_pat >= beta:
            return beta
        alpha = max(alpha, stand_pat)

        moves = self._capture_moves(board)            

        if depth == 0:
            return alpha

        for move in moves:
            board.push(move)
            score = -self._quiescence(board, -beta, -alpha, depth - 1)
            board.pop()

            if score >= beta:
                return beta
            alpha = max(alpha, score)

        return alpha

    def quiescence_search(self, board: Board, alpha: float, beta: float, depth: int) -> float:
        if board.turn == chess.WHITE:
            return self._quiescence(board, alpha, beta, depth)
        else:
            return -self._quiescence(board, -beta, -alpha, depth)

    # ----------------------------------------------------------------- time
    def _time_budget(self, board: Board, constraints: dict[str, int]) -> float:
        """Denktijd (seconden) voor deze zet. `time_limit_move` is het maximum."""
        cap = self.time_limit_move
        white = board.turn == chess.WHITE

        if "movetime" in constraints:
            budget = constraints["movetime"] / 1000 - SAFETY_MARGIN
        else:
            remaining_ms = constraints.get("wtime" if white else "btime")
            if remaining_ms is None:
                return cap  # geen klokinfo: neem het maximum
            remaining = remaining_ms / 1000
            increment = constraints.get("winc" if white else "binc", 0) / 1000
            moves_to_go = constraints.get("movestogo") or 30
            budget = remaining / moves_to_go + 0.8 * increment
            budget = min(budget, 0.9 * remaining)

        return max(MIN_BUDGET, min(budget, cap))

    def _tick(self) -> None:
        """Tel een knoop en controleer de klok. (gegeven)"""
        self.nodes += 1
        if (
            self._deadline is not None
            and self.nodes % 64 == 0
            and time.perf_counter() > self._deadline
        ):
            raise SearchTimeout

    # ---------------------------------------------------------------- search
    def minimax(self, board: Board, depth: int, alpha: float, beta: float) -> float:
        """Waarde van `board` (vanuit wit) na nog `depth` plies zoeken.

        alpha: beste score die wit hierboven al zeker kan afdwingen.
        beta:  beste score die zwart hierboven al zeker kan afdwingen.
        """
        self._tick()

        if board.is_checkmate():
            # De speler aan zet is mat. Meer resterende diepte = snellere mat =
            # extremere score, zodat de kortste mat gekozen wordt.
            if board.turn == chess.WHITE:
                return -(MATE_SCORE + depth)
            return MATE_SCORE + depth
        if board.is_stalemate() or board.is_insufficient_material():
            return 0
        if depth == 0:
            if self.use_quiescence:
                return self.quiescence_search(board, alpha, beta, MAX_QUIESCENCE_DEPTH)
            return self.utility.board_value(board)

        if board.turn == chess.WHITE:  # maximaliseren
            value = float("-inf")
            for move in self._ordered_moves(board):
                board.push(move)
                value = max(value, self.minimax(board, depth - 1, alpha, beta))
                board.pop()
                alpha = max(alpha, value)
                if alpha >= beta:
                    break  # zwart laat deze tak nooit toe
            return value

        value = float("inf")  # minimaliseren
        for move in self._ordered_moves(board):
            board.push(move)
            value = min(value, self.minimax(board, depth - 1, alpha, beta))
            board.pop()
            beta = min(beta, value)
            if alpha >= beta:
                break  # wit laat deze tak nooit toe
        return value

    # ------------------------------------------------------------- ordering
    def _ordered_moves(self, board: Board) -> list[Move]:
        """Legale zetten met schaakslagen eerst (MVV-LVA).

        Eerst wordt de lijst geschud en daarna stabiel gesorteerd: zetten met
        dezelfde ordeningsscore blijven in die willekeurige volgorde staan.
        Zo kiest de bot bij gelijke scores niet steeds de eerste zet.
        """
        moves = list(board.legal_moves)
        self.rng.shuffle(moves)
        moves.sort(key=lambda move: -self._capture_score(board, move))
        return moves

    def _capture_score(self, board: Board, move: Move) -> int:
        """0 voor een gewone zet; voor een slag: hoger = eerder bekijken.

        MVV-LVA: most valuable victim, least valuable attacker. Pion x dame
        gaat vóór dame x pion.
        """
        if not board.is_capture(move):
            return 0
        if board.is_en_passant(move):
            victim = chess.PAWN  # het geslagen stuk staat niet op het doelveld
        else:
            victim = board.piece_at(move.to_square).piece_type
        attacker = board.piece_at(move.from_square).piece_type
        return 1000 + 10 * ORDER_VALUES[victim] - ORDER_VALUES[attacker]

    # --------------------------------------------------------------- options
    @staticmethod
    def _clamp_depth(depth: object) -> int:
        return max(MIN_DEPTH, min(MAX_DEPTH, int(depth)))

    def set_option(self, name: str, value: object) -> None:
        if name == "Depth":
            self.depth = self._clamp_depth(value)
