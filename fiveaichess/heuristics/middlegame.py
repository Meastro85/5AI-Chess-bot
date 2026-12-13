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


CENTRAL = tuple(min(f, 7 - f) + min(r, 7 - r) for r in range(8) for f in range(8))  # spec 12: tabel i.p.v. rekenen per stuk


def _central(square: int) -> int:
    """0 in de hoek tot 6 in het midden van het bord."""
    return CENTRAL[square]


def context(board: Board) -> tuple[dict[int, int], dict[bool, int]]:
    """Spec 12: aanvalsmaskers van alle stukken (behalve pionnen en koningen) en de pionaanvallen per kleur, één keer per
    stelling, gedeeld door mobiliteit, koningsaanval en het eindspel."""
    att = {sq: board.attacks_mask(sq) for sq in chess.scan_forward(board.occupied & ~board.pawns & ~board.kings)}
    wp, bp = board.pawns & board.occupied_co[W], board.pawns & board.occupied_co[B]
    pawn_att = {W: (((wp << 7) & ~chess.BB_FILE_H) | ((wp << 9) & ~chess.BB_FILE_A)) & chess.BB_ALL,
                B: ((bp >> 9) & ~chess.BB_FILE_H) | ((bp >> 7) & ~chess.BB_FILE_A)}
    return att, pawn_att


def _pawn_attacks(board: Board, color: bool) -> int:
    mask = 0
    for sq in board.pieces(chess.PAWN, color):
        mask |= board.attacks_mask(sq)
    return mask


# spec 12: per (kleur, koningsveld) de kolommen naast en onder de koning met het masker van de twee velden ervoor
_SHIELD = {(color, king): tuple(
    (x, sum(chess.BB_SQUARES[chess.square(x, chess.square_rank(king) + (1 if color == W else -1) * d)]
            for d in (1, 2) if 0 <= chess.square_rank(king) + (1 if color == W else -1) * d <= 7))
    for x in (chess.square_file(king) - 1, chess.square_file(king), chess.square_file(king) + 1) if 0 <= x <= 7)
    for color in (W, B) for king in chess.SQUARES}


def _king_shelter(board: Board, color: bool) -> dict[str, float]:
    """De goedkope koningskenmerken (spec 10): alleen het koningsveld en de pionnen."""
    f = dict.fromkeys(("shield", "shield_missing", "king_open_file", "king_center"), 0.0)
    king = board.king(color)
    if king is None:
        return f
    own_pawns = board.pawns & board.occupied_co[color]
    kf = chess.square_file(king)
    wing = kf <= 2 or kf >= 5  # alleen een gerokeerde koning heeft een schild
    for x, front in _SHIELD[color, king]:
        has_shield = bool(front & own_pawns)
        if wing:
            f["shield"] += has_shield
            f["shield_missing"] += not has_shield
        f["king_open_file"] += not (own_pawns & chess.BB_FILES[x])
    d_or_e_open = not board.pawns & chess.BB_FILES[3] or not board.pawns & chess.BB_FILES[4]
    f["king_center"] = float(kf in (3, 4) and not board.has_castling_rights(color) and d_or_e_open)
    return f


def _king_attack_features(board: Board, color: bool, ctx=None) -> dict[str, float]:
    """Duur (attacks_mask per aanvaller): gaat in spec 10 naar de NNUE, blijft voor de oude modellen."""
    f = {"king_attack": 0.0, "king_defenders": 0.0}
    king = board.king(color)
    if king is None:
        return f
    zone = board.attacks_mask(king) | chess.BB_SQUARES[king]
    zone |= ((zone << 8) if color == W else (zone >> 8)) & chess.BB_ALL  # één rij vooruit
    att = (ctx or context(board))[0]
    count = weight = 0
    for pt, w in cfg.MG_ATTACKER_WEIGHT.items():
        for sq in chess.scan_forward(board.pieces_mask(pt, not color)):
            if att[sq] & zone:
                count, weight = count + 1, weight + w
    f["king_attack"] = cfg.MG_KING_ATTACK_TABLE[min(weight, 6)] if count >= 2 else 0  # minstens twee aanvallers
    f["king_defenders"] = chess.popcount(zone & board.occupied_co[color] & ~board.pawns & ~board.kings)
    return f


_EDGE_FILES = chess.BB_FILE_A | chess.BB_FILE_H
_CORNERS = {W: chess.BB_A1 | chess.BB_H1, B: chess.BB_A8 | chess.BB_H8}


def _pieces_cheap(board: Board, color: bool) -> dict[str, float]:
    """material, bishop_pair, pst, bad_knight en bad_rook met bitmaskers per stuktype (spec 12: geen piece_map)."""
    f = dict.fromkeys(("material", "bishop_pair", "pst", "bad_knight", "bad_rook"), 0.0)
    mine = board.occupied_co[color]
    for pt in chess.PIECE_TYPES:
        bb = board.pieces_mask(pt, color)
        if not bb:
            continue
        n = chess.popcount(bb)
        f["material"] += cfg.MG_VALUES.get(pt, 0) * n
        pst = cfg.MG_PST.get(pt, 0)
        if pst:
            f["pst"] += pst * (sum(CENTRAL[sq] for sq in chess.scan_forward(bb)) - 3 * n)
    f["bishop_pair"] = float(chess.popcount(board.bishops & mine) >= 2)
    f["bad_knight"] = float(chess.popcount(board.knights & mine & _EDGE_FILES))
    for sq in chess.scan_forward(board.rooks & mine & _CORNERS[color]):
        if board.pawns & chess.BB_FILES[chess.square_file(sq)]:
            f["bad_rook"] += 1
    return f


def _mobility_features(board: Board, color: bool, ctx=None) -> dict[str, float]:
    """Duur (attacks_mask per stuk): gaat in spec 10 naar de NNUE, blijft voor de oude modellen."""
    f = dict.fromkeys(("mob_knight", "mob_bishop", "mob_rook", "mob_queen", "bad_bishop"), 0.0)
    att, pawn_att = ctx or context(board)
    free = ~board.occupied_co[color] & ~pawn_att[not color] & chess.BB_ALL
    for pt in cfg.MG_MOBILITY_BASE:
        for sq in chess.scan_forward(board.pieces_mask(pt, color)):
            n = chess.popcount(att[sq] & free)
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


def features(board: Board, color: bool, ctx=None) -> dict[str, float]:
    """Alle 23 kenmerken (oude lijn): nodig voor mg_lineair_v*, de mlp-correctie en het cnn. `ctx`: zie `context`."""
    ctx = ctx or context(board)
    return {**cheap_features(board, color), **_mobility_features(board, color, ctx),
            **_king_attack_features(board, color, ctx)}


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
    non_pawn = sum(cfg.MG_VALUES[pt] * chess.popcount(board.pieces_mask(pt, c)) for pt in NON_PAWN for c in (W, B))
    return min(1.0, non_pawn / cfg.MG_KING_SAFETY_FULL_AT)


def full_features() -> bool:
    """Middenspel met alle 23 kenmerken: de basislijn, een volledig nnue-bestand, de mlp-correctie of het cnn."""
    return bool(cfg.MG_FULL or cfg.NNUE_SET == "volledig" or cfg.MG_CORRECTION or (cfg.MG_CNN_EVAL and cfg.MG_CNN))


def evaluate_middlegame(board: Board, kop_mg: float = 0.0, ctx=None) -> float:
    """Waarde in centipion vanuit de speler aan zet; `kop_mg` is de middenspelkop van de NNUE (spec 10)."""
    scale = king_scale(board)
    me, opp = board.turn, not board.turn
    if full_features():
        ctx = ctx or context(board)
        mine, theirs = features(board, me, ctx), features(board, opp, ctx)
    else:
        mine, theirs = cheap_features(board, me), cheap_features(board, opp)
    value = _weighted(mine, scale) - _weighted(theirs, scale) + cfg.MG_TEMPO + kop_mg
    if cfg.MG_CNN_EVAL and cfg.MG_CNN:  # het cnn vervangt dan de mlp: beide zijn een correctie op dezelfde lijn
        correction = cfg.MG_CNN.predict_correction(board)  # vanuit wit
        return value + (correction if me == W else -correction)
    return value + _correction(mine, theirs, scale) if cfg.MG_CORRECTION else value
