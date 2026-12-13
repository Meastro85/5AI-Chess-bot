"""Middenspel-evaluatie (ticket 10): materiaal, koningsveiligheid, mobiliteit en pionstructuur.

Spec: docs/specs/middle/02_middenspel_heuristiek.md. De functie beschrijft wat een goede
stelling is; de zoeker kiest de zet. Per kleur telt `features` aantallen (of cp), en
`config.MG_WEIGHTS` geeft het gewicht per kenmerk: dat zijn de getallen die later bijgesteld worden.
"""
import chess
from chess import Board

from fiveaichess.heuristics import config as cfg

W, B = chess.WHITE, chess.BLACK
NON_PAWN = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


def _rel_rank(square: int, color: bool) -> int:
    rank = chess.square_rank(square)
    return rank if color == W else 7 - rank


def _central(square: int) -> int:
    """0 in de hoek tot 6 in het midden van het bord."""
    f, r = chess.square_file(square), chess.square_rank(square)
    return min(f, 7 - f) + min(r, 7 - r)


def _pawn_attacks(board: Board, color: bool) -> int:
    mask = 0
    for sq in board.pieces(chess.PAWN, color):
        mask |= board.attacks_mask(sq)
    return mask


def _king_shelter(board: Board, color: bool) -> dict[str, float]:
    """De goedkope koningskenmerken (spec 10): alleen het koningsveld en de pionnen."""
    f = dict.fromkeys(("shield", "shield_missing", "king_open_file", "king_center"), 0.0)
    king = board.king(color)
    if king is None:
        return f
    own_pawns = board.pieces(chess.PAWN, color)
    kf, kr = chess.square_file(king), chess.square_rank(king)
    step = 1 if color == W else -1
    wing = kf <= 2 or kf >= 5  # alleen een gerokeerde koning heeft een schild
    for x in (x for x in (kf - 1, kf, kf + 1) if 0 <= x <= 7):
        front = [chess.square(x, kr + step * d) for d in (1, 2) if 0 <= kr + step * d <= 7]
        has_shield = any(sq in own_pawns for sq in front)
        if wing:
            f["shield"] += has_shield
            f["shield_missing"] += not has_shield
        f["king_open_file"] += not (board.pawns & chess.BB_FILES[x] & board.occupied_co[color])
    d_or_e_open = not board.pawns & chess.BB_FILES[3] or not board.pawns & chess.BB_FILES[4]
    f["king_center"] = float(kf in (3, 4) and not board.has_castling_rights(color) and d_or_e_open)
    return f


def _king_attack_features(board: Board, color: bool) -> dict[str, float]:
    """Duur (attacks_mask per aanvaller): gaat in spec 10 naar de NNUE, blijft voor de oude modellen."""
    f = {"king_attack": 0.0, "king_defenders": 0.0}
    king = board.king(color)
    if king is None:
        return f
    zone = board.attacks_mask(king) | chess.BB_SQUARES[king]
    zone |= ((zone << 8) if color == W else (zone >> 8)) & chess.BB_ALL  # één rij vooruit
    count = weight = 0
    for pt, w in cfg.MG_ATTACKER_WEIGHT.items():
        for sq in board.pieces(pt, not color):
            if board.attacks_mask(sq) & zone:
                count, weight = count + 1, weight + w
    f["king_attack"] = cfg.MG_KING_ATTACK_TABLE[min(weight, 6)] if count >= 2 else 0  # minstens twee aanvallers
    f["king_defenders"] = chess.popcount(zone & board.occupied_co[color] & ~board.pawns & ~board.kings)
    return f


def _pieces_cheap(board: Board, color: bool) -> dict[str, float]:
    """material, bishop_pair, pst, bad_knight en bad_rook uit één lus over de stukken van `color`."""
    f = dict.fromkeys(("material", "bishop_pair", "pst", "bad_knight", "bad_rook"), 0.0)
    corners = (chess.A1, chess.H1) if color == W else (chess.A8, chess.H8)
    bishops = 0
    for sq, piece in board.piece_map(mask=board.occupied_co[color]).items():
        pt = piece.piece_type
        f["material"] += cfg.MG_VALUES.get(pt, 0)
        f["pst"] += cfg.MG_PST.get(pt, 0) * (_central(sq) - 3)
        if pt == chess.BISHOP:
            bishops += 1
        elif pt == chess.KNIGHT and chess.square_file(sq) in (0, 7):
            f["bad_knight"] += 1
        elif pt == chess.ROOK and sq in corners and board.pawns & chess.BB_FILES[chess.square_file(sq)]:
            f["bad_rook"] += 1
    f["bishop_pair"] = float(bishops >= 2)
    return f


def _mobility_features(board: Board, color: bool) -> dict[str, float]:
    """Duur (attacks_mask per stuk): gaat in spec 10 naar de NNUE, blijft voor de oude modellen."""
    f = dict.fromkeys(("mob_knight", "mob_bishop", "mob_rook", "mob_queen", "bad_bishop"), 0.0)
    free = ~board.occupied_co[color] & ~_pawn_attacks(board, not color) & chess.BB_ALL
    for pt in cfg.MG_MOBILITY_BASE:
        for sq in board.pieces(pt, color):
            n = chess.popcount(board.attacks_mask(sq) & free)
            f[f"mob_{chess.piece_name(pt)}"] += n - cfg.MG_MOBILITY_BASE[pt]
            if pt == chess.BISHOP and n <= 1:  # shortcut: "opgesloten" = hooguit één veilig veld; upgrade bij ticket 13
                f["bad_bishop"] += 1
    return f


def _pawn_features_uncached(board: Board, color: bool) -> dict[str, float]:
    f = dict.fromkeys(("doubled", "isolated", "isolated_queenside", "backward", "passed", "chain"), 0.0)
    own = board.pieces(chess.PAWN, color)
    opp = board.pieces(chess.PAWN, not color)
    enemy_attacks = _pawn_attacks(board, not color)
    per_file = [chess.popcount(int(own) & chess.BB_FILES[x]) for x in range(8)]
    f["doubled"] = sum(max(0, c - 1) for c in per_file)
    step = 8 if color == W else -8
    for sq in own:
        x, r = chess.square_file(sq), _rel_rank(sq, color)
        neighbours = [a for a in (x - 1, x + 1) if 0 <= a <= 7]
        if not any(per_file[a] for a in neighbours):
            f["isolated_queenside" if x <= 3 else "isolated"] += 1
        else:
            stop = sq + step
            supported = any(_rel_rank(p, color) <= r and chess.square_file(p) in neighbours for p in own)
            if 0 <= stop <= 63 and chess.BB_SQUARES[stop] & enemy_attacks and not supported:
                f["backward"] += 1
        protected = bool(board.attackers_mask(color, sq) & int(own))
        f["chain"] += protected
        blocked = any(abs(chess.square_file(p) - x) <= 1 and _rel_rank(p, color) > r for p in opp)
        if not blocked and r in cfg.MG_PASSED:
            f["passed"] += cfg.MG_PASSED[r] * (cfg.MG_PASSED_PROTECTED if protected else 1.0)
    return f


_PAWN_CACHE: dict = {}
PAWN_CACHE_MAX = 200_000


def _pawn_features(board: Board, color: bool) -> dict[str, float]:
    """Pionkenmerken met cache: ze hangen alleen af van de pionnen. Het resultaat is gedeeld, dus niet aanpassen."""
    key = (board.pawns & board.occupied_co[W], board.pawns & board.occupied_co[B], color)
    f = _PAWN_CACHE.get(key)
    if f is None:
        if len(_PAWN_CACHE) >= PAWN_CACHE_MAX:
            _PAWN_CACHE.clear()
        f = _PAWN_CACHE[key] = _pawn_features_uncached(board, color)
    return f


def cheap_features(board: Board, color: bool) -> dict[str, float]:
    """De 15 middenspelkenmerken van spec 10 (cfg.MG_CHEAP_KEYS), zonder attacks_mask per stuk."""
    return {**_pieces_cheap(board, color), **_pawn_features(board, color), **_king_shelter(board, color)}


def features(board: Board, color: bool) -> dict[str, float]:
    """Alle 23 kenmerken (oude lijn): nodig voor mg_lineair_v*, de mlp-correctie en het cnn."""
    return {**cheap_features(board, color), **_mobility_features(board, color), **_king_attack_features(board, color)}


def _weighted(f: dict[str, float], king_scale: float) -> float:
    return sum(cfg.MG_WEIGHTS[k] * v * (king_scale if k in cfg.MG_KING_KEYS else 1.0) for k, v in f.items())


def _correction(mine: dict[str, float], theirs: dict[str, float], king_scale: float) -> float:
    """MLP-correctie van ticket 13 fase 2a, vanuit de speler aan zet (de MLP is oneven, dus dit is de juiste kant op).

    (g(f) - g(-f)) / 2 met g = uitvoer . relu(rij . f + bias): de rij.f is voor -f gewoon -z, de uitvoerbias valt weg.
    """
    x = [(mine[k] - theirs[k]) * (king_scale if k in cfg.MG_KING_KEYS else 1.0) for k in cfg.MG_WEIGHTS]
    x.append(1.0)  # tempo: de speler aan zet
    rows, bias, out = cfg.MG_CORRECTION
    total = 0.0
    for row, b, o in zip(rows, bias, out):
        z = sum(w * v for w, v in zip(row, x))
        total += o * (max(0.0, z + b) - max(0.0, b - z))
    return total / 2


def king_scale(board: Board) -> float:
    """De koningsveiligheid neemt af als het niet-pionmateriaal (beide kanten) wegvalt."""
    non_pawn = sum(cfg.MG_VALUES[pt] * len(board.pieces(pt, c)) for pt in NON_PAWN for c in (W, B))
    return min(1.0, non_pawn / cfg.MG_KING_SAFETY_FULL_AT)


def evaluate_middlegame(board: Board, kop_mg: float = 0.0) -> float:
    """Waarde in centipion vanuit de speler aan zet; `kop_mg` is de middenspelkop van de NNUE (spec 10)."""
    scale = king_scale(board)
    me, opp = board.turn, not board.turn
    full = cfg.MG_FULL or cfg.NNUE_SET == "volledig" or cfg.MG_CORRECTION or (cfg.MG_CNN_EVAL and cfg.MG_CNN)  # die horen bij de lijn met 23 kenmerken
    feats = features if full else cheap_features
    mine, theirs = feats(board, me), feats(board, opp)
    value = _weighted(mine, scale) - _weighted(theirs, scale) + cfg.MG_TEMPO + kop_mg
    if cfg.MG_CNN_EVAL and cfg.MG_CNN:  # het cnn vervangt dan de mlp: beide zijn een correctie op dezelfde lijn
        correction = cfg.MG_CNN.predict_correction(board)  # vanuit wit
        return value + (correction if me == W else -correction)
    return value + _correction(mine, theirs, scale) if cfg.MG_CORRECTION else value
