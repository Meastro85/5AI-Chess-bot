"""Eindspel-evaluatie (ticket 11): materiaal, koning in het midden, vrijpionnen, mat-technieken en remise-schalen.

Spec: docs/specs/end_game/01 en 02. Alles in eigen code, geen tablebases of `is_insufficient_material`.
Gewichten staan in `config.EG_*`. `evaluate_game` blendt middenspel en eindspel op basis van de fasewaarde.
"""
import chess
from chess import Board

from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics.middlegame import (W, B, CENTRAL, _mobility_features, _pawn_features, _rel_rank, context,
                                               evaluate_middlegame, full_features)


def phase_value(board: Board) -> float:
    """0 = kale koningen, 1 = alle stukken (gewichten zoals Stockfish)."""
    total = sum(w * chess.popcount(board.pieces_mask(pt, c)) for pt, w in cfg.EG_PHASE_WEIGHTS.items() for c in (W, B))
    return min(1.0, total / 24)


def insufficient_material(board: Board) -> bool:
    """Geen van beide kanten kan mat zetten: K+L(+L op dezelfde kleur) tegen K, K+P(aard) tegen K, K+2P tegen K."""
    if board.pawns or board.rooks or board.queens:
        return False
    knights = chess.popcount(board.knights)
    if not knights:  # shortcut: alle lopers op één kleur = remise; geen aparte controle op loper tegen loper
        return not (board.bishops & chess.BB_LIGHT_SQUARES and board.bishops & chess.BB_DARK_SQUARES)
    if board.bishops:
        return False
    return knights == 1 or (knights == 2 and any(chess.popcount(board.occupied_co[c]) == 1 for c in (W, B)))


def _manhattan(a: int, b: int) -> int:
    return abs(chess.square_file(a) - chess.square_file(b)) + abs(chess.square_rank(a) - chess.square_rank(b))


def _crushing(board: Board, color: bool) -> bool:
    """Spec 21: `color` heeft een dame of 2 torens, de verdediger alleen koning en pionnen, en geen van die pionnen
    is een vrijpion op de 5e rij of verder (dan beslist de zoeker)."""
    mine, theirs = board.occupied_co[color], board.occupied_co[not color]
    if not cfg.EG_MOPUP_WITH_PAWNS or theirs & ~(board.pawns | board.kings):
        return False
    if not (board.queens & mine or chess.popcount(board.rooks & mine) >= 2):
        return False
    return all(_rel_rank(sq, not color) < 4 for sq in _passed_pawns(board, not color))


def _mopup(board: Board, color: bool) -> float:
    """Bonus voor `color` als alleen de tegenstander nog een koning heeft en `color` kan matten."""
    loser = board.king(not color)
    winner = board.king(color)
    if loser is None or winner is None or (chess.popcount(board.occupied_co[not color]) != 1 and not _crushing(board, color)):
        return 0.0
    mine = board.occupied_co[color]
    bishops = board.bishops & mine
    if board.queens & mine or board.rooks & mine or (
            bishops & chess.BB_LIGHT_SQUARES and bishops & chess.BB_DARK_SQUARES):
        edge = 6 - CENTRAL[loser]
    elif bishops and board.knights & mine:
        # loper + paard: de juiste hoeken hebben de kleur van de loper
        corners = (chess.H1, chess.A8) if bishops & chess.BB_LIGHT_SQUARES else (chess.A1, chess.H8)
        edge = 7 - min(chess.square_distance(loser, c) for c in corners)
    else:
        return 0.0
    return cfg.EG_MOPUP_EDGE * edge + cfg.EG_MOPUP_KINGS * (14 - _manhattan(winner, loser))


def _passed_pawns(board: Board, color: bool):
    opp = board.pieces(chess.PAWN, not color)
    for sq in board.pieces(chess.PAWN, color):
        x, r = chess.square_file(sq), _rel_rank(sq, color)
        if not any(abs(chess.square_file(p) - x) <= 1 and _rel_rank(p, not color) < 7 - r for p in opp):
            yield sq


# spec 10: de 9 eindspelkenmerken zonder attacks_mask (de mobiliteit gaat naar de NNUE)
EG_KEYS = ("material", "king_centre", "doubled", "isolated", "backward", "rook_seventh",
           "passed", "king_near_passed", "rook_behind")


def full_set() -> bool:
    """Spec 11: de volledige kenmerkset (met mobiliteit) bij de basislijn of een volledig nnue-bestand."""
    return bool(cfg.MG_FULL) or cfg.NNUE_SET == "volledig"


def _terms(board: Board, color: bool, full: bool | None = None, ctx=None) -> dict[str, float]:
    """De ongewogen kenmerken van `color` (zonder mat-bonus en schaal); `eg_weights` geeft het gewicht per kenmerk.
    `full` (standaard: `full_set()`) voegt `mobility` toe, zoals vóór spec 10."""
    own_pawns = int(board.pieces(chess.PAWN, color))
    king, enemy_king = board.king(color), board.king(not color)
    f = dict.fromkeys(EG_KEYS, 0.0)
    f["material"] = sum(v * chess.popcount(board.pieces_mask(pt, color)) for pt, v in cfg.EG_VALUES.items())
    f["king_centre"] = CENTRAL[king]
    pf = _pawn_features(board, color)
    f["doubled"], f["backward"] = pf["doubled"], pf["backward"]
    f["isolated"] = pf["isolated"] + pf["isolated_queenside"]
    rooks = board.pieces(chess.ROOK, color)
    f["rook_seventh"] = sum(_rel_rank(r, color) == 6 for r in rooks)
    for sq in _passed_pawns(board, color):
        r = _rel_rank(sq, color)
        bonus = cfg.EG_PASSED.get(r, 0)
        if board.attackers_mask(color, sq) & own_pawns:
            bonus *= cfg.EG_PASSED_PROTECTED
        promotion = chess.square(chess.square_file(sq), 7 if color == W else 0)
        if chess.square_distance(enemy_king, promotion) >= cfg.EG_KING_FAR_DISTANCE:
            bonus *= cfg.EG_PASSED_KING_FAR
        f["passed"] += bonus
        f["king_near_passed"] += 7 - chess.square_distance(king, sq)
        x = chess.square_file(sq)
        f["rook_behind"] += sum(chess.square_file(rk) == x and _rel_rank(rk, color) < r for rk in rooks)
    if full_set() if full is None else full:
        # shortcut: vaste gewichten uit de config (v0), zodat data en spel gelijk rekenen; vóór spec 10 waren het de actieve MG_WEIGHTS
        mob = _mobility_features(board, color, ctx)
        f["mobility"] = sum(cfg.MG_DEFAULT[0][k] * v for k, v in mob.items() if k.startswith("mob_"))
    return f


def eg_weights() -> dict[str, float]:
    """Gewicht per kenmerk uit `_terms` (gelezen uit de config op het moment van de aanroep; met een NNUE uit dat bestand)."""
    if cfg.EG_WEIGHTS is not None:
        return dict(cfg.EG_WEIGHTS)
    w = {"material": 1.0, "king_centre": cfg.EG_KING_CENTRE, "doubled": cfg.EG_DOUBLED,
            "isolated": cfg.EG_ISOLATED, "backward": cfg.EG_BACKWARD,
            "rook_seventh": cfg.EG_ROOK_SEVENTH, "passed": 1.0, "king_near_passed": cfg.EG_KING_NEAR_PASSED,
            "rook_behind": cfg.EG_ROOK_BEHIND_PASSED}
    if full_set():
        w["mobility"] = cfg.EG_MOBILITY_FACTOR
    return w


def endgame_features(board: Board, color: bool) -> dict[str, float]:
    """Alle kenmerken van `color` voor het netwerk: `_terms` plus de mat-bonus (gewicht 1)."""
    return {**_terms(board, color), "mopup": _mopup(board, color)}


def _general(board: Board, color: bool, weights: dict[str, float] | None = None, ctx=None) -> float:
    weights = weights or eg_weights()
    return sum(weights[k] * v for k, v in _terms(board, color, ctx=ctx).items())


def _scale(board: Board) -> float:
    """Schaalfactor 0..1 voor stellingen met remisetendens (1 = normaal)."""
    wb, bb = board.pieces(chess.BISHOP, W), board.pieces(chess.BISHOP, B)
    if len(wb) == 1 and len(bb) == 1 and not (board.knights | board.rooks | board.queens):
        light = lambda bs: bool(int(bs) & chess.BB_LIGHT_SQUARES)
        if light(wb) != light(bb):
            diff = abs(len(board.pieces(chess.PAWN, W)) - len(board.pieces(chess.PAWN, B)))
            return cfg.EG_OPPOSITE_BISHOPS_2PAWNS if diff >= 2 else cfg.EG_OPPOSITE_BISHOPS
    for color in (W, B):
        pawns = board.pieces(chess.PAWN, color)
        mine = board.occupied_co[color]
        files = {chess.square_file(p) for p in pawns}
        # verkeerde loper: alleen randpionnen op één a- of h-lijn en de verdedigende koning bij het promotieveld
        if (len(board.pieces(chess.BISHOP, color)) == 1 and not (board.knights | board.rooks | board.queens)
                and pawns and files in ({0}, {7}) and chess.popcount(board.occupied_co[not color]) == 1
                and chess.popcount(mine) == 2 + len(pawns)):
            corner = chess.square(files.copy().pop(), 7 if color == W else 0)
            bishop_light = bool(int(board.pieces(chess.BISHOP, color)) & chess.BB_LIGHT_SQUARES)
            if bishop_light != bool(chess.BB_SQUARES[corner] & chess.BB_LIGHT_SQUARES) \
                    and chess.square_distance(board.king(not color), corner) <= 1:
                return 0.0
        # dame tegen één pion op de 7e rij (a-, c-, f- of h-pion) met de verdedigende koning ernaast
        if (board.queens & mine and chess.popcount(mine) == 2 and chess.popcount(board.occupied_co[not color]) == 2
                and len(board.pieces(chess.PAWN, not color)) == 1):
            pawn = next(iter(board.pieces(chess.PAWN, not color)))
            if (_rel_rank(pawn, not color) == 6 and chess.square_file(pawn) in (0, 2, 5, 7)
                    and chess.square_distance(board.king(not color), pawn) <= 1
                    and chess.square_distance(board.king(color), pawn) >= 3):
                return cfg.EG_QUEEN_VS_PAWN
    return 1.0


def evaluate_endgame(board: Board, kop_eg: float = 0.0, ctx=None) -> float:
    """Waarde in centipion vanuit de speler aan zet: (lin_eg + kop_eg + mop-up) * schaal + herhaling (spec 10)."""
    if insufficient_material(board):
        return 0.0
    me, opp = board.turn, not board.turn
    weights = eg_weights()
    score = _general(board, me, weights, ctx) - _general(board, opp, weights, ctx) + _mopup(board, me) - _mopup(board, opp) + cfg.EG_TEMPO + kop_eg
    score *= _scale(board)
    if board.is_repetition(2):  # een herhaalde stelling: de winnende kant mijdt hem, de verliezende zoekt hem
        score += -cfg.EG_REPETITION_WINNING if score > 0 else cfg.EG_REPETITION_LOSING if score < 0 else 0
    return score


def blend(board: Board) -> float:
    """p in de menging: 0 = alleen middenspel (fase >= EG_BLEND_FROM), 1 = alleen eindspel (fase <= EG_BLEND_TO)."""
    p = (cfg.EG_BLEND_FROM - phase_value(board)) / (cfg.EG_BLEND_FROM - cfg.EG_BLEND_TO)
    return min(1.0, max(0.0, p))


def evaluate_game(board: Board) -> float:
    """Middenspel en eindspel ingeblend naar de fasewaarde (stateloos, dus zonder hysterese).
    Met een NNUE (spec 10) worden beide koppen één keer berekend en aan hun fase doorgegeven."""
    p = blend(board)
    kop_mg, kop_eg = cfg.MG_NNUE.heads(board) if cfg.MG_NNUE is not None else (0.0, 0.0)
    if p == 0.0:
        return evaluate_middlegame(board, kop_mg)
    if p == 1.0:
        return evaluate_endgame(board, kop_eg)
    ctx = context(board) if full_features() or full_set() else None  # spec 12: één keer voor beide fasen
    return (1 - p) * evaluate_middlegame(board, kop_mg, ctx) + p * evaluate_endgame(board, kop_eg, ctx)
