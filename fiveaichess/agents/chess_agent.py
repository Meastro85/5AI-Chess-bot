import random
import time
from dataclasses import dataclass

import chess
from chess import Board, Move

from fiveaichess.agents.agent import Agent
from fiveaichess.heuristics import config as heuristics_config
from fiveaichess.heuristics.endgame import phase_value
from fiveaichess.heuristics.opening import is_opening, ply, rank_moves
from fiveaichess.utilities.utility import Utility

MATE_SCORE = 10_000  # veel groter dan elke materiaalwaarde
DEFAULT_DEPTH = 2
MIN_DEPTH, MAX_DEPTH = 1, 30  # met de klok bepaalt de tijd de diepte; 30 is alleen een bovengrens
MAX_QUIESCENCE_DEPTH = 8 # diepte van de quiescence search
SAFETY_MARGIN = 0.05  # seconden die we niet opmaken
MIN_BUDGET = 0.05  # minimale denktijd per zet (seconden)
MAX_HISTORY_SCORE = 100_000
TT_EXACT = "exact"
TT_LOWER = "lower"
TT_UPPER = "upper"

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


@dataclass(frozen=True)
class TTEntry:
    depth: int
    value: float
    bound: str
    move: Move | None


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
        use_opening: bool = False,
        use_tt: bool = True,
    ):
        super().__init__(utility, time_limit_move)
        self.depth = self._clamp_depth(depth)
        self.timed = timed
        self.rng = random.Random(seed)  # vaste seed = herhaalbare keuzes
        self.nodes = 0  # aantal minimax-aanroepen in de laatste calculate_move
        self.last_depth = 0  # laatst volledig afgewerkte diepte
        self.last_from_opening = False  # laatste zet kwam uit de openingsheuristiek (diepte = veiligheidscontrole)
        self.last_mate_found = False  # iteratieve verdieping stopte vroeg omdat er een gedwongen mat gevonden was
        self._last_root_score: float | None = None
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
        self.use_opening = use_opening  # openingsheuristic (ticket 9)
        self.use_tt = use_tt
        self.transposition_table: dict[tuple, TTEntry] = {}
        self.tt_hits = 0
        self.max_tt_entries = 500_000
        self.killer_moves: dict[int, list[Move]] = {}
        self.history_scores: dict[tuple[bool, int, int], int] = {}
        self._root_depth = 0

    # ------------------------------------------------------------------ root
    def calculate_move(self, board: Board, constraints: dict[str, int] = {}) -> Move:
        if not any(board.legal_moves):
            raise ValueError("Cannot calculate a move when the board has no legal moves")

        self.transposition_table.clear()
        self.tt_hits = 0
        self._last_root_score = None
        self.last_from_opening = False
        self.last_mate_found = False

        # De zettenlijst (move_stack) is nodig om de opening te vergrendelen; die
        # gaat verloren in de kopie hieronder, dus de opening wordt eerst beoordeeld.
        if self.use_opening and is_opening(board) and not self._can_claim_draw(board):
            self.nodes = 0
            self.last_from_opening = True
            self.last_depth = 2  # _safe_moves: 2 plies (+ quiescence) per kandidaatzet
            return self._opening_move(board.copy())

        # We werken op een kopie: een time-out midden in de zoekboom mag het
        # bord van de aanroeper nooit in een tussentoestand achterlaten.
        board = board.copy()  # met zetgeschiedenis: het eindspel herkent herhaalde stellingen
        self.nodes = 0

        if "depth" in constraints:  # 'go depth N': vaste diepte, geen klok
            depth = self._clamp_depth(constraints["depth"])
            self.last_depth = depth
            return self._search_root(board, depth)[0]

        if not self.timed:
            self.last_depth = self.depth
            return self._search_root(board, self.depth)[0]

        budget = self._time_budget(board, constraints)
        if heuristics_config.TIME_DYNAMIC and board.legal_moves.count() == 1:
            self.last_depth = 1
            return next(iter(board.legal_moves))  # enige zet: niet zoeken
        return self._iterative_deepening(
            board, self.depth, budget, self._hard_budget(budget, board, constraints)
        )

    def calculate_action(
        self, board: Board, constraints: dict[str, int] = {}
    ) -> Move | None:
        """Return a move, or None when a claimable draw is at least as good."""
        move = self.calculate_move(board, constraints)
        score = self._last_root_score
        if score is None or not self._can_claim_draw(board):
            return move

        draw_is_at_least_as_good = (
            score <= 0.0 if board.turn == chess.WHITE else score >= 0.0
        )
        return None if draw_is_at_least_as_good else move

    def _iterative_deepening(
        self, board: Board, max_depth: int, budget: float | None, hard: float | None = None
    ) -> Move:
        """Zoek diepte 1, 2, ... en bewaar de beste zet van de laatste volledig
        afgewerkte diepte. budget=None betekent geen tijdslimiet.
        Met `hard` (dynamisch tijdsbeheer) is `budget` de zachte limiet, die na elke diepte
        door de stabiliteit en de scoreval wordt geschaald, en `hard` het afbreekpunt."""
        start = time.perf_counter()
        limit = budget if hard is None else hard
        deadline = None if limit is None else start + limit

        best_move: Move | None = None
        self.last_depth = 0
        t_prev: float | None = None  # duur van de vorige diepte
        stable, prev_own = 0, None  # opeenvolgende diepten met dezelfde zet; score (eigen kant) van de vorige diepte

        for depth in range(1, max_depth + 1):
            # Diepte 1 moet altijd klaarkomen, zodat er altijd een zet is.
            self._deadline = deadline if depth > 1 else None
            t0 = time.perf_counter()
            try:
                move, score = self._search_root(board, depth, first_move=best_move)
            except SearchTimeout:
                break  # onvolledige diepte wordt weggegooid
            finally:
                self._deadline = None

            stable = stable + 1 if move == best_move else 1
            best_move = move
            self.last_depth = depth
            own = score if board.turn == chess.WHITE else -score
            drop = None if prev_own is None else prev_own - own
            prev_own = own

            if abs(score) >= MATE_SCORE:
                self.last_mate_found = True
                break  # gedwongen mat gevonden, dieper zoeken verandert niets
            t = time.perf_counter() - t0
            if hard is not None and depth >= 3 and time.perf_counter() - start >= budget * self._soft_scale(stable, drop):
                break  # zachte limiet bereikt
            if deadline is not None and not self._next_depth_fits(t, t_prev, deadline - time.perf_counter()):
                break  # de volgende diepte zou naar schatting toch afbreken
            t_prev = t

        return best_move

    def _search_root(
        self, board: Board, depth: int, first_move: Move | None = None
    ) -> tuple[Move, float]:
        """Beste zet en score op een vaste diepte. `first_move` (de beste zet
        van de vorige diepte) wordt als eerste bekeken."""
        self._root_depth = depth
        self._reset_accumulator(board)  # ook na een SearchTimeout van de vorige diepte
        key = self._tt_key(board)
        entry = self.transposition_table.get(key) if self.use_tt else None
        tt_move = entry.move if entry is not None and entry.depth >= depth else None
        if entry is not None and entry.depth >= depth and entry.bound == TT_EXACT:
            self.tt_hits += 1
            self._last_root_score = entry.value
            return entry.move, entry.value

        moves = self._ordered_moves(board, tt_move)
        if first_move in moves:
            moves.remove(first_move)
            moves.insert(0, first_move)

        maximizing = board.turn == chess.WHITE
        best_move = moves[0]
        best_score = float("-inf") if maximizing else float("inf")
        alpha, beta = float("-inf"), float("inf")

        for move in moves:
            self._push(board, move)
            score = self.minimax(board, depth - 1, alpha, beta)
            self._pop(board)

            if maximizing and score > best_score:
                best_move, best_score = move, score
                alpha = max(alpha, score)
            elif not maximizing and score < best_score:
                best_move, best_score = move, score
                beta = min(beta, score)

        if self.use_tt:
            self._store_tt(key, depth, best_score, TT_EXACT, best_move)
        self._last_root_score = best_score
        return best_move, best_score

    def _capture_moves(self, board: Board) -> list[Move]:
        """Alle legale zetten die een stuk slaan, in willekeurige volgorde."""
        moves = list(board.generate_legal_captures())  # spec 12: niet eerst alle zetten genereren
        moves.sort(key=lambda move: -self._capture_score(board, move))
        return moves

    def _quiescence(self, board: Board, alpha: float, beta: float, depth: int, checked: bool = False) -> float:
        """`checked`: minimax heeft mat, pat en onvoldoende materiaal voor deze stelling al gecontroleerd (spec 12)."""
        self._tick()

        in_check = board.is_check()
        if in_check:
            moves = list(board.legal_moves)
            if not moves:
                return -MATE_SCORE
        elif not checked and heuristics_config.QS_PAT_CONTROLE and board.is_stalemate():
            return 0.0
        if not checked and board.is_insufficient_material():
            return 0.0

        if in_check:
            if board.is_repetition(3):
                return 0.0

            for move in moves:
                self._push(board, move)
                score = -self._quiescence(board, -beta, -alpha, depth - 1)
                self._pop(board)

                if score >= beta:
                    return beta
                alpha = max(alpha, score)

            return alpha

        stand_pat = self.utility.board_value(board)
        if board.turn == chess.BLACK:
            stand_pat = -stand_pat

        if stand_pat >= beta:
            return beta
        alpha = max(alpha, stand_pat)

        if depth <= 0:
            return alpha

        for move in self._capture_moves(board):
            self._push(board, move)
            score = -self._quiescence(board, -beta, -alpha, depth - 1)
            self._pop(board)

            if score >= beta:
                return beta
            alpha = max(alpha, score)

        return alpha

    def quiescence_search(self, board: Board, alpha: float, beta: float, depth: int, checked: bool = False) -> float:
        if board.turn == chess.WHITE:
            return self._quiescence(board, alpha, beta, depth, checked)
        else:
            return -self._quiescence(board, -beta, -alpha, depth, checked)

    def _tt_key(self, board: Board) -> tuple:
        """Stelling en enige evaluatiestatus die door legale bordgeschiedenis beïnvloed wordt.
        spec 12: _transposition_key (private python-chess, zelfde inhoud als de polyglot-hash) i.p.v. de hash elke keer
        opnieuw te berekenen; python-chess staat daarom vast in requirements.txt."""
        return board._transposition_key(), board.halfmove_clock >= 4 and board.is_repetition(2)  # herhaling kan pas na 4 omkeerbare plies

    @staticmethod
    def _reset_accumulator(board: Board) -> None:
        """Spec 12: de NNUE-accumulator volgt vanaf hier `board`; elke zet in de zoekboom gaat via _push/_pop."""
        if heuristics_config.MG_NNUE is not None:
            heuristics_config.MG_NNUE.reset(board)

    @staticmethod
    def _push(board: Board, move: Move) -> None:
        net = heuristics_config.MG_NNUE
        if net is None:
            board.push(move)
        else:
            net.push(board, move)

    @staticmethod
    def _pop(board: Board) -> None:
        net = heuristics_config.MG_NNUE
        if net is None:
            board.pop()
        else:
            net.pop(board)

    @staticmethod
    def _can_claim_draw(board: Board) -> bool:
        if board.halfmove_clock >= 99 and board.can_claim_fifty_moves():
            return True
        return board.halfmove_clock >= 7 and board.can_claim_threefold_repetition()

    def _store_tt(
        self,
        key: tuple[int, bool],
        depth: int,
        value: float,
        bound: str,
        move: Move | None = None,
    ) -> None:
        if not self.use_tt:
            return
        current = self.transposition_table.get(key)
        if current is not None and current.depth > depth:
            return
        if current is not None and current.depth == depth:
            if current.bound == TT_EXACT and bound != TT_EXACT:
                return
        if len(self.transposition_table) >= self.max_tt_entries:
            self.transposition_table.clear()
        self.transposition_table[key] = TTEntry(depth, value, bound, move)

    # -------------------------------------------------------------- opening
    def _safe_moves(self, board: Board) -> set[Move]:
        """Zetten die na 2 plies (met quiescence) niet meer dan SAFETY_MARGIN
        pion kosten dan de beste zet. Geen opstellingsbonus mag een stuk weggeven.
        Spec 10: met de volledige evaluatie van de bot (self.utility), niet meer met alleen materiaal."""
        sign = 1 if board.turn == chess.WHITE else -1
        quiescence, self.use_quiescence = self.use_quiescence, True
        try:
            values = {}
            self._reset_accumulator(board)
            for move in list(board.legal_moves):
                self._push(board, move)
                values[move] = sign * self.minimax(board, 1, float("-inf"), float("inf"))
                self._pop(board)
        finally:
            self.use_quiescence = quiescence
        best = max(values.values())
        return {m for m, v in values.items() if v >= best - heuristics_config.SAFETY_MARGIN}

    def _opening_move(self, board: Board) -> Move:
        """Beste veilige zet volgens de heuristic; bij (bijna) gelijke score willekeurig."""
        safe = self._safe_moves(board)
        # zet 1 als wit: kies willekeurig een profiel uit de repertoire; daarna beslist het bord
        first = None
        if ply(board) == 0:
            first = (self.rng.choice(heuristics_config.WHITE_PROFILES),)
        elif ply(board) == 1 and board.piece_at(chess.E4):  # zwart tegen 1.e4
            first = (self.rng.choice(heuristics_config.BLACK_VS_E4),)
        elif ply(board) == 1 and board.piece_at(chess.D4):  # zwart tegen 1.d4 (spec 15 en 16)
            first = (self.rng.choice(heuristics_config.BLACK_VS_D4),)
        ranked = [(m, s) for m, s in rank_moves(board, first) if m in safe]
        best = ranked[0][1]
        return self.rng.choice([m for m, s in ranked if s >= best - heuristics_config.EQUAL_TOLERANCE])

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
            cfg = heuristics_config
            given = constraints.get("movestogo")
            moves_to_go = given or max(cfg.TIME_MIN_MOVES_TO_GO, cfg.TIME_GAME_MOVES - board.fullmove_number)
            budget = (remaining / moves_to_go + 0.8 * increment) * self._time_factor(board) * self._complexity_factor(board)
            budget = min(budget, 0.9 * remaining)
            if not given:
                budget = min(budget, cfg.TIME_MAX_SHARE * remaining)

        return max(MIN_BUDGET, min(budget, cap))

    def _hard_budget(self, soft: float, board: Board, constraints: dict[str, int]) -> float | None:
        """Harde limiet bij dynamisch tijdsbeheer; None = oud gedrag (uit, vaste zettijd, geen klok of weinig tijd)."""
        cfg = heuristics_config
        remaining_ms = constraints.get("wtime" if board.turn == chess.WHITE else "btime")
        if not cfg.TIME_DYNAMIC or "movetime" in constraints or remaining_ms is None:
            return None
        remaining = remaining_ms / 1000
        if remaining < cfg.TIME_LOW_THRESHOLD:  # shortcut: laag-tijdmodus = het gewone (kleine) budget, zonder dynamiek
            return None
        return min(cfg.TIME_HARD_FACTOR * soft, 0.9 * remaining - SAFETY_MARGIN, self.time_limit_move)

    @staticmethod
    def _soft_scale(stable: int, drop: float | None) -> float:
        """Factor op de zachte limiet: stabiele beste zet korter, instabiele of scoreval langer (spec tijdsbeheer 2.2)."""
        cfg = heuristics_config
        f4, f3, funstable = cfg.TIME_SOFT_FACTORS
        thr, f_drop, f_drop_max = cfg.TIME_DROP_FACTORS
        scale = f4 if stable >= 4 else f3 if stable == 3 else funstable if stable <= 2 else 1.0
        if drop is not None and drop > thr:
            scale *= f_drop_max if drop > 2 * thr else f_drop
        return scale

    @staticmethod
    def _endgame_share(board: Board) -> float:
        """0 in het middenspel tot 1 in het eindspel, lineair ertussen (zoals de evaluatie-blend in evaluate_game)."""
        cfg = heuristics_config
        p = (cfg.EG_BLEND_FROM - phase_value(board)) / (cfg.EG_BLEND_FROM - cfg.EG_BLEND_TO)
        return min(1.0, max(0.0, p))

    @staticmethod
    def _time_factor(board: Board) -> float:
        """Tijdsfactor per fase (ticket 6, uitbreiding): middenspel MG, eindspel EG, ertussen lineair."""
        cfg = heuristics_config
        return cfg.TIME_FACTOR_MG + (cfg.TIME_FACTOR_EG - cfg.TIME_FACTOR_MG) * ChessAgent._endgame_share(board)

    @staticmethod
    def _complexity_factor(board: Board) -> float:
        """Tijdsfactor uit de diepteschatting van het cnn (ticket 13 fase 2b): een scherpe stelling krijgt meer tijd, een
        rustige minder (grenzen COMPLEXITY_MIN en COMPLEXITY_MAX). Alleen in het middenspel waarop het cnn getraind is
        (ertussen vloeiend uitgefaseerd); zonder cnn 1. Het budget blijft daarna begrensd door de klok."""
        cfg = heuristics_config
        if cfg.MG_CNN is None:
            return 1.0
        c = min(cfg.COMPLEXITY_MAX, max(cfg.COMPLEXITY_MIN, cfg.MG_CNN.predict_depth(board) / cfg.MG_CNN.median))
        return 1.0 + (1.0 - ChessAgent._endgame_share(board)) * (c - 1.0)

    @staticmethod
    def _next_depth_fits(t: float, t_prev: float | None, rest: float) -> bool:
        """Past de volgende diepte in de resterende tijd? Schat t * b, met b = t / t_prev (2 tot 8)."""
        if t_prev is None:  # shortcut: na diepte 1 is er geen verhouding; diepte 2 is goedkoop
            return rest > 0
        b = min(8.0, max(2.0, t / max(t_prev, 1e-6)))
        return t * b < rest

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

        key = self._tt_key(board)
        entry = self.transposition_table.get(key) if self.use_tt else None
        if entry is not None and entry.depth >= depth:
            if entry.bound == TT_EXACT:
                self.tt_hits += 1
                return entry.value
            if entry.bound == TT_LOWER:
                alpha = max(alpha, entry.value)
            else:
                beta = min(beta, entry.value)
            if alpha >= beta:
                self.tt_hits += 1
                return entry.value

        if key[1]:  # spec 21: een herhaalde stelling in de zoekboom is remise (de winnaar mijdt hem, de verliezer zoekt hem)
            return 0.0  # shortcut: geen contempt; voeg die toe als de bot gelijke stellingen te gretig herhaalt

        alpha_orig, beta_orig = alpha, beta
        best_move = None

        # Eén zettenlijst per knoop (mat, pat en zetordening); op diepte 0 worden de zetten niet gebruikt.
        moves = list(board.legal_moves) if depth > 0 else None
        if moves is None:
            mated = board.is_checkmate()
            drawn = not mated and (board.is_stalemate() or board.is_insufficient_material())
        else:
            mated = not moves and board.is_check()
            drawn = not mated and (not moves or board.is_insufficient_material())

        if mated:
            # De speler aan zet is mat. Meer resterende diepte = snellere mat =
            # extremere score, zodat de kortste mat gekozen wordt.
            if board.turn == chess.WHITE:
                value = -(MATE_SCORE + depth)
            else:
                value = MATE_SCORE + depth
            self._store_tt(key, depth, value, TT_EXACT)
            return value
        if drawn:
            self._store_tt(key, depth, 0.0, TT_EXACT)
            return 0.0
        if depth == 0:
            if self.use_quiescence:
                value = self.quiescence_search(board, alpha, beta, MAX_QUIESCENCE_DEPTH, checked=True)
                bound = (
                    TT_UPPER if value <= alpha_orig
                    else TT_LOWER if value >= beta_orig
                    else TT_EXACT
                )
            else:
                value = self.utility.board_value(board)
                bound = TT_EXACT
            self._store_tt(key, depth, value, bound)
            return value

        if board.turn == chess.WHITE:  # maximaliseren
            value = float("-inf")
            for move in self._move_iter(board, entry.move if entry is not None else None, depth, moves):
                self._push(board, move)
                value = max(value, self.minimax(board, depth - 1, alpha, beta))
                self._pop(board)
                if value > alpha:
                    best_move = move
                alpha = max(alpha, value)
                if alpha >= beta:
                    self._record_quiet_cutoff(board, move, depth)
                    break  # zwart laat deze tak nooit toe
            bound = TT_UPPER if value <= alpha_orig else TT_LOWER if value >= beta_orig else TT_EXACT
            self._store_tt(key, depth, value, bound, best_move)
            return value

        value = float("inf")  # minimaliseren
        for move in self._move_iter(board, entry.move if entry is not None else None, depth, moves):
            self._push(board, move)
            value = min(value, self.minimax(board, depth - 1, alpha, beta))
            self._pop(board)
            if value < beta:
                best_move = move
            beta = min(beta, value)
            if alpha >= beta:
                self._record_quiet_cutoff(board, move, depth)
                break  # wit laat deze tak nooit toe
        bound = TT_LOWER if value >= beta_orig else TT_UPPER if value <= alpha_orig else TT_EXACT
        self._store_tt(key, depth, value, bound, best_move)
        return value

    # ------------------------------------------------------------- ordering
    def _ordered_moves(
        self, board: Board, tt_move: Move | None = None, depth: int = 0, moves: list[Move] | None = None
    ) -> list[Move]:
        """Legale zetten geordend op TT, promotie, slag en quiet heuristics."""
        moves = list(board.legal_moves) if moves is None else moves
        self.rng.shuffle(moves)
        killers = self.killer_moves.get(max(0, self._root_depth - depth), ())
        moves.sort(key=lambda m: self._move_score(board, m, tt_move, killers), reverse=True)
        return moves

    def _move_iter(self, board: Board, tt_move: Move | None, depth: int, moves: list[Move]):
        """De zetten van een knoop in volgorde. ZOEK_SNEL: zonder schudden en met de volgorde pas bepaald als nodig."""
        if heuristics_config.ZOEK_SNEL:
            return self._staged_moves(board, tt_move, depth, moves)
        return self._ordered_moves(board, tt_move, depth, moves)

    def _staged_moves(self, board: Board, tt_move: Move | None, depth: int, moves: list[Move]):
        """Dezelfde volgorde als _ordered_moves (zonder schudden), maar de slagen en de rest worden pas gesorteerd als
        de vorige groep niet afsnijdt. De board is bij elke volgende zet weer teruggezet door de aanroeper (_pop)."""
        killers = self.killer_moves.get(max(0, self._root_depth - depth), ())
        if tt_move in moves:
            yield tt_move
        else:
            tt_move = None
        tactical, quiet = [], []
        for move in moves:
            if move != tt_move:
                (tactical if move.promotion or board.is_capture(move) else quiet).append(move)
        for group in (tactical, quiet):
            yield from sorted(group, key=lambda m: self._move_score(board, m, None, killers), reverse=True)

    def _move_score(self, board: Board, move: Move, tt_move: Move | None, killers) -> int:
        if move == tt_move:
            return 2_000_000
        capture_score = self._capture_score(board, move)
        if move.promotion:
            return 1_500_000 + ORDER_VALUES[move.promotion] * 100 + capture_score
        if capture_score:
            return 1_000_000 + capture_score
        if killers and move == killers[0]:
            return 800_000 + self._history_score(board, move)
        if len(killers) > 1 and move == killers[1]:
            return 790_000 + self._history_score(board, move)
        return self._history_score(board, move)

    def _history_key(self, board: Board, move: Move) -> tuple[bool, int, int]:
        return board.turn, move.from_square, move.to_square

    def _history_score(self, board: Board, move: Move) -> int:
        return self.history_scores.get(self._history_key(board, move), 0)

    def _record_quiet_cutoff(self, board: Board, move: Move, depth: int) -> None:
        if board.is_capture(move) or move.promotion:
            return

        ply_from_root = max(0, self._root_depth - depth)
        killers = self.killer_moves.setdefault(ply_from_root, [])
        if move not in killers:
            killers.insert(0, move)
            del killers[2:]

        key = self._history_key(board, move)
        bonus = depth * depth
        if self.history_scores.get(key, 0) + bonus >= MAX_HISTORY_SCORE:
            self.history_scores = {
                history_key: value // 2
                for history_key, value in self.history_scores.items()
            }
        self.history_scores[key] = min(
            MAX_HISTORY_SCORE, self.history_scores.get(key, 0) + bonus
        )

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