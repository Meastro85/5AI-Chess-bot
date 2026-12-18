"""Openingsheuristic (ticket 9): de Engelse opening als profiel met algemene regels.

Geen openingsboek en geen zettenlijst: alles wordt uit het bord afgeleid
(UCI is stateloos). Een zet krijgt een score uit algemene features plus de
doelen van het actieve profiel; `rank_moves` sorteert alle legale zetten.
Spec: claude/specs/01_engelse_opening_profiel.md en 02_fase_einde_tests_kalibratie.md.
"""
import chess
from chess import Board, Move

from fiveaichess.heuristics import config as cfg

W, B = chess.WHITE, chess.BLACK
CENTER = (chess.D4, chess.E4, chess.D5, chess.E5)
CENTER_FILES = chess.BB_FILE_C | chess.BB_FILE_D | chess.BB_FILE_E
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}
START_VALUE = 78  # beide kanten, pionnen meegeteld
HOME_MINORS = {
    W: {chess.B1, chess.C1, chess.F1, chess.G1},
    B: {chess.B8, chess.C8, chess.F8, chess.G8},
}
QUEEN_HOME = {W: chess.D1, B: chess.D8}
ENGLISH = {**cfg.ENGLISH_GOALS, **cfg.ENGLISH_PENALTIES}
ITALIAN = {**cfg.ITALIAN_GOALS, **cfg.ITALIAN_PENALTIES}
ITALIAN_BLACK = {**cfg.ITALIAN_BLACK_GOALS, **cfg.ITALIAN_PENALTIES}
CARO = {**cfg.CARO_GOALS, **cfg.CARO_PENALTIES}
FRENCH = {**cfg.FRENCH_GOALS, **cfg.FRENCH_PENALTIES}
SICILIAN = {**cfg.SICILIAN_GOALS, **cfg.SICILIAN_PENALTIES}
LONDON = {**cfg.LONDON_GOALS, **cfg.LONDON_PENALTIES}
QGD = {**cfg.QGD_GOALS, **cfg.QGD_PENALTIES}
KID = {**cfg.KID_GOALS, **cfg.KID_PENALTIES}
C3 = {**cfg.C3_GOALS, **cfg.C3_PENALTIES}
CATALAN = {**cfg.CATALAN_GOALS, **cfg.CATALAN_PENALTIES}
CLASSIC = cfg.CLASSIC_GOALS
FAMILY = {
    "english": "english", "english_black": "english", "reversed": "english",
    "italian": "italian", "italian_black": "italian", "caro_black": "caro",
    "french_black": "french", "sicilian_black": "sicilian", "london": "london", "qgd_black": "qgd", "kid_black": "kid", "c3": "c3", "catalan": "catalan", "classic": "classic",
}


def ply(board: Board) -> int:
    """Aantal gespeelde halve zetten, uit de FEN afgeleid."""
    return 2 * (board.fullmove_number - 1) + (board.turn == B)


def _has(board: Board, square: int, piece_type: int, color: bool) -> bool:
    piece = board.piece_at(square)
    return piece is not None and piece.piece_type == piece_type and piece.color == color


def _developed(board: Board, color: bool) -> int:
    minors = board.pieces(chess.KNIGHT, color) | board.pieces(chess.BISHOP, color)
    return sum(1 for sq in minors if sq not in HOME_MINORS[color])


def _castled(board: Board, color: bool) -> bool:
    return board.king(color) in ((chess.G1, chess.C1) if color == W else (chess.G8, chess.C8))


def _as_white(board: Board, color: bool) -> Board:
    """Het bord met `color` als wit: een spiegeling geeft zwart dezelfde regels."""
    return board if color == W else board.mirror()


# ------------------------------------------------------------ algemene features
def general_features(board: Board, color: bool) -> dict[str, float]:
    opp = not color
    queens = board.pieces(chess.QUEEN, color)
    queen_out = bool(queens) and QUEEN_HOME[color] not in queens
    return {
        "center_pawns": sum(1 for s in CENTER if _has(board, s, chess.PAWN, color)),
        "center_control": sum(1 for s in CENTER if board.is_attacked_by(color, s)),
        "development": _developed(board, color) - _developed(board, opp),
        "early_queen": int(queen_out and ply(board) < 12 and _developed(board, color) < 2),
        "castled": int(_castled(board, color)),
        "lost_castling": int(not _castled(board, color) and not board.has_castling_rights(color)),
    }


# --------------------------------------------------------------------- profiel
def _english_flags(b: Board, p: int) -> dict[str, bool]:
    """Doelen en straffen van de Engelse opening, met wit als profielhouder."""
    own = lambda sq, pt: _has(b, sq, pt, W)
    g3, bg2 = own(chess.G3, chess.PAWN), own(chess.G2, chess.BISHOP)
    pawn_block = own(chess.E4, chess.PAWN) or own(chess.F3, chess.PAWN)
    return {
        "c4": own(chess.C4, chess.PAWN),
        "c3": own(chess.C3, chess.KNIGHT),
        "g3": g3,
        "g2": bg2,
        "f3": own(chess.F3, chess.KNIGHT),
        "castled": b.king(W) == chess.G1 and p < cfg.CASTLE_BEFORE_PLY,
        "d3_or_e3": own(chess.D3, chess.PAWN) or own(chess.E3, chess.PAWN),
        "open_diagonal": bg2 and not pawn_block,
        "blocked_bishop": bg2 and pawn_block,
        "weakened_wing": g3 and bg2 and not (own(chess.H2, chess.PAWN) and own(chess.F2, chess.PAWN)),
    }


def _reversed_flags(b: Board, p: int) -> dict[str, bool]:
    """Zwart tegen 1.c4: ...e5, ...Nc6, ...Nf6 en ...d5 of ...g6/...Bg7."""
    own = lambda sq, pt: _has(b, sq, pt, B)
    return {
        "e5": own(chess.E5, chess.PAWN),
        "c6": own(chess.C6, chess.KNIGHT),
        "f6": own(chess.F6, chess.KNIGHT),
        "d5_or_g6": own(chess.D5, chess.PAWN) or (own(chess.G6, chess.PAWN) and own(chess.G7, chess.BISHOP)),
        "castled": b.king(B) == chess.G8 and p < cfg.CASTLE_BEFORE_PLY,
    }


def _italian_flags(b: Board, p: int) -> dict[str, bool]:
    """Italiaanse opening, wit: e4, Pf3, Lc4 (b3/a2 als terugtocht), c3, d3, rokade."""
    own = lambda sq, pt: _has(b, sq, pt, W)
    developed = _developed(b, W)
    return {
        "e4": own(chess.E4, chess.PAWN),
        "f3": own(chess.F3, chess.KNIGHT),
        "bishop": any(own(sq, chess.BISHOP) for sq in (chess.C4, chess.B3, chess.A2)),
        "c3": own(chess.C3, chess.PAWN),
        "d3": own(chess.D3, chess.PAWN),
        "castled": b.king(W) == chess.G1 and p < cfg.CASTLE_BEFORE_PLY,
        "d2_or_e1": own(chess.D2, chess.KNIGHT) or own(chess.E1, chess.ROOK),
        "early_ng5": own(chess.G5, chess.KNIGHT) and developed < 3,
        "d4_without_c3": own(chess.D4, chess.PAWN) and not own(chess.C3, chess.PAWN) and developed < 3,
        "early_wing_pawn": not (own(chess.H2, chess.PAWN) and own(chess.A2, chess.PAWN)) and developed < 3,
    }


def _italian_black_flags(b: Board, p: int) -> dict[str, bool]:
    """Italiaanse opening, zwart: ...e5, ...Nc6, ...Bc5 (b6/a7), ...Nf6, ...d6, rokade."""
    own = lambda sq, pt: _has(b, sq, pt, B)
    developed = _developed(b, B)
    return {
        "e5": own(chess.E5, chess.PAWN),
        "f6": own(chess.F6, chess.KNIGHT),
        "nc6": own(chess.C6, chess.KNIGHT),
        "bishop": any(own(sq, chess.BISHOP) for sq in (chess.C5, chess.B6, chess.A7)),
        "d6": own(chess.D6, chess.PAWN),
        "castled": b.king(B) == chess.G8 and p < cfg.CASTLE_BEFORE_PLY,
        "early_ng5": own(chess.G4, chess.KNIGHT) and developed < 3,
        "early_wing_pawn": not own(chess.H7, chess.PAWN) and developed < 3,  # ...a6 is hier toegestaan
    }


def _caro_flags(b: Board, p: int) -> dict[str, bool]:
    """Caro-Kann (zwart): ...c6 en ...d5, de lichtveldige loper naar buiten vóór ...e6."""
    own = lambda sq, pt: _has(b, sq, pt, B)
    pawn = lambda sq: own(sq, chess.PAWN)
    home = own(chess.C8, chess.BISHOP)
    exchanged = pawn(chess.D5) and not (b.pawns & b.occupied_co[B] & chess.BB_FILE_C)  # ...cxd5
    flags = {
        "c6": pawn(chess.C6) or exchanged,
        "d5": pawn(chess.D5),
        "bishop": any(own(sq, chess.BISHOP) for sq in (chess.F5, chess.G4, chess.G6)),
        "e6": pawn(chess.E6) and not home,
        "knight": own(chess.F6, chess.KNIGHT) or own(chess.D7, chess.KNIGHT),
        "second_piece": (own(chess.F6, chess.KNIGHT) and own(chess.D7, chess.KNIGHT))
        or own(chess.D6, chess.BISHOP) or own(chess.E7, chess.BISHOP),
        "castled": b.king(B) == chess.G8 and p < cfg.CARO_CASTLE_BEFORE_PLY,
        "early_e6": pawn(chess.E6) and home,
        "bishop_trapped": own(chess.F5, chess.BISHOP) and b.is_attacked_by(W, chess.F5)
        and all(b.piece_at(sq) for sq in (chess.G6, chess.G4, chess.D7)),
        "f6_or_b5": pawn(chess.F6) or pawn(chess.B5),
    }
    base = all(flags[k] for k in ("c6", "d5", "bishop", "e6", "knight"))
    flags["wing_pawn"] = not base and not all(pawn(sq) for sq in (chess.H7, chess.G7, chess.A7))
    return flags


def _caro(b: Board) -> bool:
    """Zwart speelt (of kan nog spelen) ...c6 met ...d5 tegen 1.e4, of Slavisch tegen 1.d4."""
    bp = lambda sq: _has(b, sq, chess.PAWN, B)
    wp = lambda sq: _has(b, sq, chess.PAWN, W)
    if bp(chess.E5) or bp(chess.C5):  # Italiaans of ...c5: ander profiel
        return False
    if bp(chess.G6) or _has(b, chess.G7, chess.BISHOP, B):  # KID of Pirc (spec 19)
        return False
    # wit moet nog een d-pion hebben, anders is het een geruilde Siciliaanse structuur
    exchange = bp(chess.D5) and not (b.pawns & b.occupied_co[B] & chess.BB_FILE_C) and bool(b.pawns & b.occupied_co[W] & chess.BB_FILE_D)
    # shortcut: c5 (zonder terugpakken) schakelt het profiel af zonder structuurcontrole
    d_traded = not b.pawns & b.occupied_co[B] & chess.BB_FILE_D  # ...dxe4 (Klassiek)
    if not ((bp(chess.D7) or bp(chess.D5) or d_traded) and (bp(chess.C6) or exchange or (bp(chess.C7) and bp(chess.D7) and not bp(chess.E6)))):
        return False
    white_e4 = wp(chess.E4) or wp(chess.E5) or _has(b, chess.E4, chess.KNIGHT, W)
    return white_e4 or exchange or (bp(chess.C6) and bp(chess.D5) and not bp(chess.E6))


def _french_flags(b: Board, p: int) -> dict[str, bool]:
    """Frans (zwart): ...e6 en ...d5, de pionbreuk ...c5 en een plan voor de loper op c8."""
    own = lambda sq, pt: _has(b, sq, pt, B)
    pawn = lambda sq: own(sq, chess.PAWN)
    home = own(chess.C8, chess.BISHOP)
    black_pawns = b.pawns & b.occupied_co[B]
    exchanged = pawn(chess.D5) and not black_pawns & chess.BB_FILE_E  # ...exd5
    flags = {
        "e6": pawn(chess.E6) or exchanged,
        "d5": pawn(chess.D5),
        "knight": own(chess.F6, chess.KNIGHT) or own(chess.C6, chess.KNIGHT),
        # shortcut: "c5 met steun" is hier c7 met een paard op c6 en een pion op d5; upgrade bij ticket 13
        "c5": pawn(chess.C5) or (pawn(chess.C7) and own(chess.C6, chess.KNIGHT) and pawn(chess.D5)),
        "second_piece": (own(chess.F6, chess.KNIGHT) and own(chess.C6, chess.KNIGHT))
        or own(chess.E7, chess.BISHOP) or own(chess.D6, chess.BISHOP),
        "castled": b.king(B) == chess.G8 and p < cfg.FRENCH_CASTLE_BEFORE_PLY,
        "bishop_plan": not home or pawn(chess.B6),
        "dxe4": not black_pawns & chess.BB_FILE_D,
        "bishop_stuck": home and p >= cfg.FRENCH_CASTLE_BEFORE_PLY and not pawn(chess.B6),
    }
    base = all(flags[k] for k in ("e6", "d5", "knight", "c5", "second_piece"))
    flags["wing_pawn"] = not base and not all(pawn(sq) for sq in (chess.H7, chess.G7, chess.A7))
    flags["f_pawn"] = not base and (pawn(chess.F5) or pawn(chess.F6))
    return flags


def _french(b: Board) -> bool:
    """Wit speelde e4 en zwart heeft ...e6 (of ...exd5) met een d-pion op d7/d5 (of al geruild)."""
    bp = lambda sq: _has(b, sq, chess.PAWN, B)
    black_pawns = b.pawns & b.occupied_co[B]
    # Ruil-Frans: ook wits e-pion is weg; mét witte e-pion is het Damegambiet na cxd5 (spec 15)
    exchange = bp(chess.D5) and not black_pawns & chess.BB_FILE_E and not b.pawns & b.occupied_co[W] & chess.BB_FILE_E
    if bp(chess.E5) or not (bp(chess.E6) or exchange):
        return False
    if not (bp(chess.D7) or bp(chess.D5) or not black_pawns & chess.BB_FILE_D):
        return False
    if bp(chess.C5) and not bp(chess.D5):  # ...c5 met ...e6 zonder ...d5: Siciliaans
        return False
    white_e4 = _has(b, chess.E4, chess.PAWN, W) or _has(b, chess.E5, chess.PAWN, W) or _has(b, chess.E4, chess.KNIGHT, W)
    return white_e4 or exchange


def _sicilian_flags(b: Board, p: int) -> dict[str, bool]:
    """Siciliaans (zwart): ...c5, ...Pf6, steun in het centrum, snel rokeren."""
    own = lambda sq, pt: _has(b, sq, pt, B)
    pawn = lambda sq: own(sq, chess.PAWN)
    black_pawns = b.pawns & b.occupied_co[B]
    traded = not black_pawns & chess.BB_FILE_C and not b.pawns & b.occupied_co[W] & chess.BB_FILE_D
    king = b.king(B)
    flags = {
        "c5": pawn(chess.C5) or traded,  # of de c-pion is tegen wits d-pion geruild
        "f6": own(chess.F6, chess.KNIGHT),
        "center": pawn(chess.D6) or pawn(chess.E6),
        "knight": own(chess.C6, chess.KNIGHT) or own(chess.D7, chess.KNIGHT) or own(chess.G7, chess.BISHOP),
        "bishop": any(own(sq, chess.BISHOP) for sq in (chess.E7, chess.G7, chess.E6)),
        "castled": king == chess.G8 and p < cfg.SICILIAN_CASTLE_BEFORE_PLY,
        "counterplay": own(chess.C8, chess.ROOK) or pawn(chess.B5) or pawn(chess.A6),
        "e5_early": pawn(chess.E5) and not (own(chess.C6, chess.KNIGHT) or pawn(chess.D6)),
        "king_center": king in (chess.D8, chess.E8, chess.F8) and p >= cfg.SICILIAN_CASTLE_BEFORE_PLY
        and (b.pawns & (chess.BB_FILE_D | chess.BB_FILE_E)).bit_count() < 4,
        "queen_grab": own(chess.B2, chess.QUEEN) and _developed(b, B) < _developed(b, W),
    }
    base = all(flags[k] for k in ("c5", "f6", "center", "knight", "bishop"))
    flags["d5_early"] = pawn(chess.D5) and not base
    flags["wing_pawn"] = (pawn(chess.H6) or pawn(chess.G5)) and king == chess.E8
    return flags


def _sicilian(b: Board) -> bool:
    """Wit speelde e4 (of e5) en zwart heeft ...c5, of de c-pion is tegen wits d-pion geruild."""
    black_c = b.pawns & b.occupied_co[B] & chess.BB_FILE_C
    traded = not black_c and not b.pawns & b.occupied_co[W] & chess.BB_FILE_D
    if not (_has(b, chess.C5, chess.PAWN, B) or traded):
        return False
    # shortcut: de gesloten c-pion die vastzit (spec 6, punt 4) schakelt het profiel niet af
    return _has(b, chess.E4, chess.PAWN, W) or _has(b, chess.E5, chess.PAWN, W)


def _london_flags(b: Board, p: int) -> dict[str, bool]:
    """Londen-systeem (wit): d4, de donkerveldige loper naar buiten vóór e3, Pf3, c3, Ld3, Pbd2."""
    own = lambda sq, pt: _has(b, sq, pt, W)
    pawn = lambda sq: own(sq, chess.PAWN)
    home = own(chess.C1, chess.BISHOP)
    flags = {
        "d4": pawn(chess.D4),
        "bishop": any(own(sq, chess.BISHOP) for sq in (chess.F4, chess.G3, chess.H2, chess.E5)),
        "f3": own(chess.F3, chess.KNIGHT),
        "e3": pawn(chess.E3) and not home,
        "c3": pawn(chess.C3),
        "light_bishop": own(chess.D3, chess.BISHOP) or own(chess.E2, chess.BISHOP),
        "nd2": own(chess.D2, chess.KNIGHT),
        "castled": b.king(W) == chess.G1 and p < cfg.LONDON_CASTLE_BEFORE_PLY,
        "early_e3": pawn(chess.E3) and home,
        "nc3_before_c3": own(chess.C3, chess.KNIGHT),
        "b2_hangs": pawn(chess.B2) and bool(b.attackers(B, chess.B2) & b.pieces(chess.QUEEN, B))
        and not b.is_attacked_by(W, chess.B2),
    }
    base = all(flags[k] for k in ("d4", "bishop", "f3", "e3"))
    # spec 14 doel 9: retraite voor Lf4 via h3 (veld h2) of een vrij veld g3
    flags["retreat"] = base and (pawn(chess.H3) or b.piece_at(chess.G3) is None)
    flags["wing_pawn"] = not base and any(pawn(sq) for sq in (chess.A4, chess.G4, chess.H4))
    return flags


def _london(b: Board) -> bool:
    """Wit heeft een pion op d4 en geen pion op c4 of e4 (anders Catalaans/Damegambiet of e4-profiel).
    shortcut: afschakelen na ruil van Lf4 plus verbroken c3-d4-e3 (spec 14, punt 4) niet gebouwd."""
    pawn = lambda sq: _has(b, sq, chess.PAWN, W)
    return pawn(chess.D4) and not pawn(chess.C4) and not pawn(chess.E4)


def _qgd_flags(b: Board, p: int) -> dict[str, bool]:
    """Damegambiet geweigerd (zwart): ...d5 en ...e6, Pf6, Le7, rokade en een breuk (...c5 of ...e5)."""
    own = lambda sq, pt: _has(b, sq, pt, B)
    pawn = lambda sq: own(sq, chess.PAWN)
    home = own(chess.C8, chess.BISHOP)
    exchanged = pawn(chess.D5) and not b.pawns & b.occupied_co[B] & chess.BB_FILE_E  # ...exd5
    flags = {
        "d5": pawn(chess.D5),
        "e6": pawn(chess.E6) or exchanged,
        "f6": own(chess.F6, chess.KNIGHT),
        "bishop": any(own(sq, chess.BISHOP) for sq in (chess.E7, chess.D6, chess.B4)),
        "castled": b.king(B) == chess.G8 and p < cfg.QGD_CASTLE_BEFORE_PLY,
        "second": own(chess.D7, chess.KNIGHT) or pawn(chess.C6),
        # shortcut: "met steun" is hier c7 met een paard op c6 (zoals bij het Frans); upgrade bij ticket 13
        "break": pawn(chess.C5) or pawn(chess.E5) or (pawn(chess.C7) and own(chess.C6, chess.KNIGHT)),
        "bishop_plan": not home or pawn(chess.B6),
        "e5_early": pawn(chess.E5) and b.is_attacked_by(W, chess.E5) and not b.is_attacked_by(B, chess.E5),
        "pinned_f6": own(chess.F6, chess.KNIGHT) and _has(b, chess.G5, chess.BISHOP, W)
        and not own(chess.E7, chess.BISHOP) and not pawn(chess.H6),
        "bishop_stuck": home and p >= cfg.QGD_BISHOP_STUCK_PLY and not pawn(chess.B6),
    }
    base = all(flags[k] for k in ("d5", "e6", "f6", "bishop"))
    flags["wing_pawn"] = not base and (not pawn(chess.G7) or pawn(chess.H5))
    return flags


def _qgd(b: Board) -> bool:
    """Wit heeft een pion op d4 en zwart een pion op d5. Slavisch (...c6) gaat vóór via `_caro`.
    shortcut: ...dxc4 schakelt het profiel af (geen d5-pion) en verliest zo de doelen; upgrade bij ticket 13."""
    # shortcut: zonder witte e-pion (geruild Frans) blijft de familie Frans; upgrade bij ticket 13
    return (_has(b, chess.D4, chess.PAWN, W) and _has(b, chess.D5, chess.PAWN, B)
            and bool(b.pawns & b.occupied_co[W] & chess.BB_FILE_E))


def _kid_flags(b: Board, p: int) -> dict[str, bool]:
    """Koningsindisch (zwart): Pf6, g6 + Lg7, rokade, d6 en een breuk (...e5 of ...c5)."""
    own = lambda sq, pt: _has(b, sq, pt, B)
    pawn = lambda sq: own(sq, chess.PAWN)
    broke = pawn(chess.E5) or pawn(chess.C5)
    return {
        "f6": own(chess.F6, chess.KNIGHT),
        "g6": pawn(chess.G6),
        "g7": own(chess.G7, chess.BISHOP),
        "castled": b.king(B) == chess.G8 and p < cfg.KID_CASTLE_BEFORE_PLY,
        "d6": pawn(chess.D6),
        # shortcut: "klaar met steun" is hier e7 + d6 met een paard op c6 of d7; upgrade bij ticket 13
        "break": broke or (pawn(chess.E7) and pawn(chess.D6) and (own(chess.C6, chess.KNIGHT) or own(chess.D7, chess.KNIGHT))),
        "second": any(own(sq, chess.KNIGHT) for sq in (chess.C6, chess.D7, chess.A6)),
        "diagonal": own(chess.G7, chess.BISHOP) and not pawn(chess.F6)
        and (not pawn(chess.E5) or _has(b, chess.D5, chess.PAWN, W)),  # gesloten keten mag
        "no_break": p >= cfg.KID_NO_BREAK_PLY and not broke and not pawn(chess.F5),
        "wing_pawn": not broke and (pawn(chess.H6) or pawn(chess.H5) or pawn(chess.G5)),
        "bishop_traded": pawn(chess.G6) and not own(chess.G7, chess.BISHOP)
        and not b.pieces_mask(chess.BISHOP, B) & chess.BB_DARK_SQUARES,
        "king_center": b.king(B) in (chess.D8, chess.E8, chess.F8) and p >= cfg.KID_KING_CENTER_PLY,
    }


def _kid(b: Board) -> bool:
    """Wit heeft een pion op d4 (of d5: gesloten keten), zwart speelt Pf6/g6 zonder ...d5 of ...e6.
    shortcut: 1.c4 en 1.Pf3 zonder d4 blijven Engels-gespiegeld (spec 16: ZWART_TEGEN_C4 niet gebouwd)."""
    wp = lambda sq: _has(b, sq, chess.PAWN, W)
    bp = lambda sq: _has(b, sq, chess.PAWN, B)
    if not (wp(chess.D4) or wp(chess.D5)) or bp(chess.D5) or bp(chess.E6):
        return False
    if wp(chess.E4) and not wp(chess.C4) and not cfg.KI_PIRC_ACTIEF:  # 1.e4 d6 2.d4: Pirc, standaard uit
        return False
    return _has(b, chess.F6, chess.KNIGHT, B) or bp(chess.G6)


def _c3_flags(b: Board, p: int) -> dict[str, bool]:
    """c3-systeem (wit): e4 (of e5), c3, d4 gedekt, Pf3, loper, rokade."""
    own = lambda sq, pt: _has(b, sq, pt, W)
    pawn = lambda sq: own(sq, chess.PAWN)
    w_att, b_att = len(b.attackers(W, chess.D4)), len(b.attackers(B, chess.D4))
    flags = {
        "e": pawn(chess.E4) or pawn(chess.E5),
        "c3": pawn(chess.C3),
        # gesteund door c3, of de c-pion is op d4 teruggenomen (geen witte c-pion meer)
        "d4": pawn(chess.D4) and (pawn(chess.C3) or not b.pawns & b.occupied_co[W] & chess.BB_FILE_C),
        "f3": own(chess.F3, chess.KNIGHT),
        "bishop": any(own(sq, chess.BISHOP) for sq in (chess.D3, chess.E2, chess.C4)),
        "castled": b.king(W) == chess.G1 and p < cfg.C3_CASTLE_BEFORE_PLY,
        "advance": pawn(chess.D4) and pawn(chess.E5) and w_att >= b_att,
        "nc3_before_c3": own(chess.C3, chess.KNIGHT),
        "d4_weak": pawn(chess.D4) and b_att > w_att,
        "e5_loose": pawn(chess.E5) and not pawn(chess.D4),
    }
    base = all(flags[k] for k in ("e", "c3", "d4", "f3"))
    flags["wing_pawn"] = not base and (pawn(chess.A4) or pawn(chess.G4))
    return flags


def _c3(b: Board) -> bool:
    """Wit heeft e4 (of e5) zonder c4 en zwart speelt ...c5 (spec 19: niet tegen Frans en Caro-Kann).
    Spec 20: ook na ...cxd4 zolang wit c3 heeft (gambiet) of d4 bezet (c-pion op d4 teruggenomen).
    Zonder witte d-pion en zonder c3 (Open Siciliaans) is het profiel af.
    shortcut: IQP-weging en opp_gambit niet gebouwd; trigger G (IQP) valt samen met F; upgrade bij ticket 13."""
    wp = lambda sq: _has(b, sq, chess.PAWN, W)
    bp = lambda sq: _has(b, sq, chess.PAWN, B)
    if not (wp(chess.E4) or wp(chess.E5)) or wp(chess.C4) or bp(chess.E5):
        return False
    if not b.pawns & b.occupied_co[W] & chess.BB_FILE_D and not wp(chess.C3):
        return False
    if not wp(chess.C3) and _has(b, chess.F3, chess.KNIGHT, W):
        return False  # 2.Nf3 zonder c3: Open Siciliaans (spec 20), geen c3-systeem
    if bp(chess.C5):
        return True
    return not b.pawns & b.occupied_co[B] & chess.BB_FILE_C and (wp(chess.D4) or wp(chess.C3))


def _catalan_flags(b: Board, p: int) -> dict[str, bool]:
    """Catalaans (wit): d4, c4, g3 + Lg2 met vrije diagonaal, Pf3, rokade, de damevleugel ontwikkeld."""
    own = lambda sq, pt: _has(b, sq, pt, W)
    pawn = lambda sq: own(sq, chess.PAWN)
    g3, bg2 = pawn(chess.G3), own(chess.G2, chess.BISHOP)
    pawn_block = pawn(chess.E4) or pawn(chess.F3)
    castled = b.king(W) == chess.G1
    return {
        "d4": pawn(chess.D4),
        "c4": pawn(chess.C4),
        "g3": g3,
        "g2": bg2,
        "f3": own(chess.F3, chess.KNIGHT),
        "open_diagonal": bg2 and not pawn_block,
        "castled": castled and p < cfg.CATALAN_CASTLE_BEFORE_PLY,
        "queenside": own(chess.C2, chess.QUEEN) or own(chess.A4, chess.QUEEN) or own(chess.D2, chess.KNIGHT)
        or own(chess.C3, chess.KNIGHT) or any(own(sq, chess.BISHOP) for sq in (chess.B2, chess.D2, chess.G5, chess.F4)),
        "blocked_bishop": bg2 and pawn_block and not (own(chess.F3, chess.KNIGHT) and castled),
        "weakened_wing": g3 and bg2 and not (pawn(chess.H2) and pawn(chess.F2)),
        "c1_stuck": own(chess.C1, chess.BISHOP) and p >= cfg.CATALAN_C1_STUCK_PLY and not pawn(chess.B3)
        and b.piece_at(chess.D2) is not None,
        "pawn_behind": p >= cfg.CATALAN_PAWN_BEHIND_PLY and len(b.pieces(chess.PAWN, W)) < len(b.pieces(chess.PAWN, B))
        and _developed(b, W) <= _developed(b, B),
    }


def _catalan(b: Board) -> bool:
    """Wit heeft d4 en c4 (of ...dxc4 met de fianchetto gespeeld), geen pion op e4, en geen e3/Lf4/Lg5
    zolang de fianchetto ontbreekt (dat is Damegambiet of Londen).
    shortcut: Qa4+ in de open variant en opp_gambit niet apart behandeld, upgrade bij ticket 13."""
    wp = lambda sq: _has(b, sq, chess.PAWN, W)
    wb = lambda sq: _has(b, sq, chess.BISHOP, W)
    fianchetto = wp(chess.G3) or wb(chess.G2)
    if not wp(chess.D4) or (wp(chess.E4) and not fianchetto):  # met fianchetto beëindigt e4 de opening (trigger G)
        return False
    if not (wp(chess.C4) or (_has(b, chess.C4, chess.PAWN, B) and fianchetto)):
        return False
    if wp(chess.E3) or wb(chess.F4) or wb(chess.G5):
        return fianchetto
    # zonder fianchetto alleen vroeg (1.d4 d5 2.c4 e.d.) en zonder ...e5/...c5: zo stuurt het profiel naar g3
    return fianchetto or (ply(b) <= 3 and not (_has(b, chess.E5, chess.PAWN, B) or _has(b, chess.C5, chess.PAWN, B)))


def _catalan_state(b: Board) -> str | None:
    """Toestand van zwart tegen het Catalaans (spec 18, punt 3). Prefix cat_."""
    bp = lambda sq: _has(b, sq, chess.PAWN, B)
    if bp(chess.C4):
        return "cat_open"
    if _has(b, chess.B4, chess.BISHOP, B):
        return "cat_bb4"
    if bp(chess.D5) and bp(chess.E6):
        return "cat_closed"
    if bp(chess.D5) and bp(chess.C6):
        return "cat_slav"
    if bp(chess.G6) and _has(b, chess.G7, chess.BISHOP, B):
        return "cat_fianchetto"
    if bp(chess.C5) and not bp(chess.D5):
        return "cat_benoni"
    return None


def _classic_state(b: Board) -> str | None:
    """Wit-structuur met e4 en d4 (spec 20): open_sicilian, caro, french, kid; anders None."""
    wp = lambda sq: _has(b, sq, chess.PAWN, W)
    bp = lambda sq: _has(b, sq, chess.PAWN, B)
    file_pawns = lambda c, f: b.pawns & b.occupied_co[c] & f
    if bp(chess.G6) and wp(chess.C4) and wp(chess.E4) and (wp(chess.D4) or wp(chess.D5)):
        return "kid"
    if wp(chess.E4) and not file_pawns(W, chess.BB_FILE_D) and not file_pawns(B, chess.BB_FILE_C):
        return "open_sicilian"
    e_ok = wp(chess.E4) or wp(chess.E5) or not file_pawns(W, chess.BB_FILE_E)  # ...dxe4 en Pxe4: geen witte e-pion meer
    if bp(chess.C6) and wp(chess.D4) and not wp(chess.C4) and e_ok and (wp(chess.E4) or not file_pawns(W, chess.BB_FILE_E)):
        return "caro"
    if bp(chess.E6) and wp(chess.D4) and (wp(chess.E4) or wp(chess.E5)) and not wp(chess.C4):
        return "french"
    return None


def _classic_flags(b: Board, p: int) -> dict[str, bool]:
    own = lambda sq, pt: _has(b, sq, pt, W)
    return {
        "nc3": own(chess.C3, chess.KNIGHT),
        "nf3": any(own(sq, chess.KNIGHT) for sq in (chess.F3, chess.D4, chess.B3, chess.E2)),
        "bishop": any(own(sq, chess.BISHOP) for sq in (chess.E2, chess.E3, chess.D3, chess.G5, chess.F4, chess.C4, chess.B5)),
        "castled": _castled(b, W) and p < cfg.CLASSIC_CASTLE_BEFORE_PLY,
    }


def _plan_flags(kind: str, b: Board) -> dict[str, bool]:
    """Fase-2-doelen (spec 19). Alles uit het bord; kleuren liggen vast per profiel."""
    wp = lambda sq: _has(b, sq, chess.PAWN, W)
    bp = lambda sq: _has(b, sq, chess.PAWN, B)
    w = lambda sq, pt: _has(b, sq, pt, W)
    k = lambda sq, pt: _has(b, sq, pt, B)
    wq = lambda sq: _has(b, sq, chess.QUEEN, W)
    wfile = lambda f: b.pawns & b.occupied_co[W] & f
    if kind == "classic":
        st = _classic_state(b)
        off = {n: False for n in cfg.PLANS["classic"]}
        if st == "open_sicilian":
            off.update(
                be3_f3_qd2=w(chess.E3, chess.BISHOP) and (wp(chess.F3) or wp(chess.F4)) and wq(chess.D2),
                castle_long=b.king(W) == chess.C1,
                be2_f4=w(chess.E2, chess.BISHOP) and wp(chess.F4),
            )
        elif st == "caro":
            off.update(
                ng3_h4=w(chess.G3, chess.KNIGHT) and (wp(chess.H4) or w(chess.F4, chess.BISHOP)),
                qd3_trade=wq(chess.D3) or (w(chess.D3, chess.BISHOP) and wq(chess.E2)),
                castle_long=b.king(W) == chess.C1,
            )
        elif st == "kid":
            off.update(
                center_hold=wp(chess.C4) and wp(chess.D4) and wp(chess.E4) and _castled(b, W),
                d5_or_ne1=(wp(chess.D5) and bp(chess.E5)) or w(chess.E1, chess.KNIGHT),
                be3_qd2=w(chess.E3, chess.BISHOP) and wq(chess.D2),
            )
        elif st == "french":
            off.update(
                bg5_e5=w(chess.G5, chess.BISHOP) and wp(chess.E5),
                f4_qd2=wp(chess.F4) and wq(chess.D2),
            )
        return off
    if kind == "french_black":
        return {
            "qb6_nc6_pressure": bp(chess.C5) and k(chess.C6, chess.KNIGHT) and wp(chess.E5)
            and (k(chess.B6, chess.QUEEN) or k(chess.C7, chess.QUEEN)),
            "ne7_nf5": wp(chess.E5) and (k(chess.E7, chess.KNIGHT) or k(chess.F5, chess.KNIGHT)),
            "bxc3_qc7": wp(chess.C3) and not wp(chess.B2) and (k(chess.C7, chess.QUEEN) or k(chess.E7, chess.KNIGHT)),
            "bd7_nbc6": k(chess.D7, chess.BISHOP) and k(chess.C6, chess.KNIGHT),
        }
    if kind == "sicilian_black":
        return {
            "nbd7_qc7": k(chess.D7, chess.KNIGHT) and k(chess.C7, chess.QUEEN),
            "be6_with_e5": k(chess.E6, chess.BISHOP) and bp(chess.E5) and bp(chess.A6),
            "b5_a6": bp(chess.B5) and bp(chess.A6) and _castled(b, B),
            "rook_c8": k(chess.C8, chess.ROOK) or k(chess.B8, chess.ROOK),
        }
    if kind == "english":
        return {
            "rb1_b4": w(chess.B1, chess.ROOK) and wp(chess.B4),
            "nd5_outpost": w(chess.D5, chess.KNIGHT) and not (bp(chess.C6) or bp(chess.E6)),
            "d3_with_g3": wp(chess.D3) and w(chess.G2, chess.BISHOP) and w(chess.F3, chess.KNIGHT),
            "a3_prophylaxis": wp(chess.A3) and 8 <= ply(b) <= 16,
        }
    if kind == "c3":
        return {
            "d4_recaptured": wp(chess.D4) and not wfile(chess.BB_FILE_C) and not b.pawns & b.occupied_co[B] & chess.BB_FILE_C,
            "bishop_b3_d3": w(chess.B3, chess.BISHOP) or w(chess.D3, chess.BISHOP),
            "nc3_or_na3": w(chess.C3, chess.KNIGHT) or w(chess.A3, chess.KNIGHT),
            "h3": wp(chess.H3),
        }
    if kind == "london":
        return {
            "ne5": w(chess.E5, chess.KNIGHT) and wp(chess.D4) and not (bp(chess.D6) or bp(chess.F6)),
            "bd3_queen": w(chess.D3, chess.BISHOP) and any(w(sq, chess.QUEEN) for sq in (chess.E2, chess.C2, chess.F3)),
            "rook_open": any(w(sq, chess.ROOK) for sq in (chess.C1, chess.D1, chess.E1)),
        }
    if kind == "catalan":
        no_c = not b.pawns & b.occupied_co[W] & chess.BB_FILE_C
        no_d = not b.pawns & b.occupied_co[B] & chess.BB_FILE_D
        return {
            "c4_pressure": bp(chess.C4) and b.is_attacked_by(W, chess.C4),
            "c4_regained": no_c and no_d and not bp(chess.C4)
            and len(b.pieces(chess.PAWN, W)) == len(b.pieces(chess.PAWN, B)),
            "a4_pawn": wp(chess.A4) and bp(chess.C4),
            "rook_d1_c1": w(chess.D1, chess.ROOK) or w(chess.C1, chess.ROOK),
        }
    if kind == "italian":
        return {"bb3": w(chess.B3, chess.BISHOP), "h3": wp(chess.H3), "nbd2": w(chess.D2, chess.KNIGHT)}
    if kind == "italian_black":
        return {"a6_ba7": bp(chess.A6) and k(chess.A7, chess.BISHOP), "h6": bp(chess.H6)}
    if kind == "kid_black":
        closed = wp(chess.D5) and bp(chess.E5)
        return {
            "ne7_after_d5": closed and k(chess.E7, chess.KNIGHT),
            "nd7": closed and k(chess.D7, chess.KNIGHT),
            "f5_storm": closed and bp(chess.F5),
        }
    if kind == "caro_black":
        return {
            "nd7_nf6": k(chess.D7, chess.KNIGHT) and k(chess.F6, chess.KNIGHT),
            "be7_after_bf5": k(chess.E7, chess.BISHOP) and not k(chess.C8, chess.BISHOP),
        }
    if kind == "qgd_black":
        return {
            "nbd7_c6": k(chess.D7, chess.KNIGHT) and bp(chess.C6),
            "capablanca": k(chess.D5, chess.KNIGHT) and not wp(chess.C4),
        }
    return {}


def _plan_score(kind: str, board: Board, color: bool) -> float:
    if kind not in cfg.PLANS or ply(board) >= cfg.PLAN_UNTIL_PLY or not _profile_done(board, color):
        return 0.0
    return sum(cfg.PLANS[kind][name] for name, on in _plan_flags(kind, board).items() if on)


def _kind(board: Board, color: bool) -> str | None:
    if color == W:
        pawn = lambda sq: _has(board, sq, chess.PAWN, W)
        if pawn(chess.C4) and not pawn(chess.D4) and not pawn(chess.E4):
            return "english"
        # shortcut: na 1.e4 (ply 1) telt het profiel al, voordat zwart ...e5 speelde
        if pawn(chess.E4) and not pawn(chess.C4) and (
            _has(board, chess.E5, chess.PAWN, B) or ply(board) <= 1
        ) and (board.pawns & board.occupied_co[B] & chess.BB_FILE_C or ply(board) <= 1):  # spec 20: niet na ...cxd4
            return "italian"
        if _c3(board):
            return "c3"
        if _catalan(board):  # vóór Londen: d4+c4+fianchetto (ook na ...dxc4) is Catalaans
            return "catalan"
        if _classic_state(board):  # spec 20: vóór Londen, anders claimt Londen na ...dxe4
            return "classic"
        if _london(board):
            return "london"
        return None
    if _caro(board):
        return "caro_black"
    if _french(board):
        return "french_black"
    if _sicilian(board):
        return "sicilian_black"
    if _qgd(board):
        return "qgd_black"
    if _kid(board):
        return "kid_black"
    if _has(board, chess.C4, chess.PAWN, W):
        return "reversed"
    if _has(board, chess.E4, chess.PAWN, W) and _has(board, chess.E5, chess.PAWN, B):
        return "italian_black"
    if _has(board, chess.C5, chess.PAWN, B) and not (
        _has(board, chess.D5, chess.PAWN, B) or _has(board, chess.E5, chess.PAWN, B)
    ):
        return "english_black"
    return None


def active_profile(board: Board, color: bool, profiles: tuple[str, ...] | None = None) -> str | None:
    """'english' (wit), 'english_black' (zwart met ...c5-opstelling), 'reversed'
    (zwart tegen 1.c4), 'italian' (wit na e4 en ...e5), 'italian_black' (zwart na e4 e5), 'london' (wit, d4 zonder c4/e4)
    of None. Een afwijking schakelt af. `profiles` beperkt tot een of meer families."""
    kind = _kind(board, color)
    return kind if kind is None or profiles is None or FAMILY[kind] in profiles else None


def profile_score(board: Board, color: bool, profiles: tuple[str, ...] | None = None) -> float:
    kind = active_profile(board, color, profiles)
    p = ply(board)
    if kind == "english":
        flags, weights = _english_flags(board, p), ENGLISH
    elif kind == "english_black":
        flags, weights = _english_flags(board.mirror(), p), ENGLISH
    elif kind == "reversed":
        flags, weights = _reversed_flags(board, p), cfg.REVERSED_GOALS | cfg.ENGLISH_PENALTIES
    elif kind == "italian":
        flags, weights = _italian_flags(board, p), ITALIAN
    elif kind == "italian_black":
        flags, weights = _italian_black_flags(board, p), ITALIAN_BLACK
    elif kind == "caro_black":
        flags, weights = _caro_flags(board, p), CARO
    elif kind == "french_black":
        flags, weights = _french_flags(board, p), FRENCH
    elif kind == "sicilian_black":
        flags, weights = _sicilian_flags(board, p), SICILIAN
    elif kind == "london":
        flags, weights = _london_flags(board, p), LONDON
    elif kind == "qgd_black":
        flags, weights = _qgd_flags(board, p), QGD
    elif kind == "kid_black":
        flags, weights = _kid_flags(board, p), KID
    elif kind == "c3":
        flags, weights = _c3_flags(board, p), C3
    elif kind == "catalan":
        flags, weights = _catalan_flags(board, p), CATALAN
    elif kind == "classic":
        flags, weights = _classic_flags(board, p), CLASSIC
    else:
        return 0.0
    return sum(weights[k] for k, on in flags.items() if on and k in weights) + _plan_score(kind, board, color)


# ------------------------------------------------------ reactie op tegenstander
def _italian_state(b: Board) -> str | None:
    """Toestand van zwart tegen de Italiaanse opening van wit (spec 3, punt 3)."""
    pawn = lambda sq: _has(b, sq, chess.PAWN, B)
    queens = b.pieces(chess.QUEEN, B)
    if pawn(chess.D5):
        return "opp_d5_break"
    if pawn(chess.A6) or pawn(chess.B5):
        return "opp_bishop_attack"
    if queens and chess.D8 not in queens and _developed(b, B) < 2:
        return "opp_early_queen"
    if _has(b, chess.F6, chess.KNIGHT, B):
        return "opp_two_knights"
    if _has(b, chess.C6, chess.KNIGHT, B) and _has(b, chess.C5, chess.BISHOP, B):
        return "opp_symmetric"
    return None


def _french_state(b: Board) -> str | None:
    """Toestand van wit tegen het Frans van zwart (spec 5, punt 3). Prefix fr_: de namen
    opp_advance en opp_classical horen bij Caro-Kann en hebben daar andere gewichten."""
    wp = lambda sq: _has(b, sq, chess.PAWN, W)
    wn = lambda sq: _has(b, sq, chess.KNIGHT, W)
    white_e = b.pawns & b.occupied_co[W] & chess.BB_FILE_E
    black_e = b.pawns & b.occupied_co[B] & chess.BB_FILE_E
    if any(_has(b, sq, chess.QUEEN, W) for sq in (chess.G4, chess.H5)) or wn(chess.G5):
        return "fr_kingside_attack"
    if wp(chess.E5):
        return "fr_advance"
    if wn(chess.C3) and _has(b, chess.B4, chess.BISHOP, B):
        return "fr_winawer"
    if wn(chess.D2) and wp(chess.D4):
        return "fr_tarrasch"
    if wn(chess.C3) and _has(b, chess.F6, chess.KNIGHT, B):
        return "fr_classical"
    if _has(b, chess.D5, chess.PAWN, B) and not white_e and not black_e:
        return "fr_exchange"
    if wn(chess.F3) and wp(chess.D3) and wp(chess.G3):
        return "fr_kia"
    return None  # shortcut: opp_gambit niet herkend, upgrade bij ticket 13


def _sicilian_state(b: Board) -> str | None:
    """Toestand van wit tegen het Siciliaans van zwart (spec 6, punt 3)."""
    wp = lambda sq: _has(b, sq, chess.PAWN, W)
    wn = lambda sq: _has(b, sq, chess.KNIGHT, W)
    wb = lambda sq: _has(b, sq, chess.BISHOP, W)
    if wb(chess.E3) and (wp(chess.F3) or wp(chess.G4) or _has(b, chess.D2, chess.QUEEN, W)):
        return "opp_attack"
    if wp(chess.F4) and (wn(chess.F3) or wn(chess.C3)):
        return "opp_grand_prix"
    if wb(chess.B5):
        return "opp_rossolimo"
    if wn(chess.D4) and not b.pawns & b.occupied_co[W] & chess.BB_FILE_D:
        return "opp_open"
    if wp(chess.C3) and not wp(chess.D4):
        return "opp_alapin"
    if wn(chess.C3) and wp(chess.G3):
        return "opp_closed"
    return None  # shortcut: opp_gambit niet herkend, upgrade bij ticket 13


def _caro_state(b: Board) -> str | None:
    """Toestand van wit tegen de Caro-Kann van zwart (spec 4, punt 3)."""
    wp = lambda sq: _has(b, sq, chess.PAWN, W)
    wn = lambda sq: _has(b, sq, chess.KNIGHT, W)
    e_pawn = bool(b.pawns & b.occupied_co[W] & chess.BB_FILE_E)
    if _has(b, chess.F5, chess.BISHOP, B) and b.is_attacked_by(W, chess.F5):
        return "opp_bishop_harass"
    if wp(chess.E5):
        return "opp_advance"
    if wn(chess.E4):
        return "opp_classical"
    if wp(chess.F3):
        return "opp_fantasy"
    if wp(chess.C4) and not e_pawn:
        return "opp_panov"
    if not e_pawn and not wp(chess.C4) and _has(b, chess.D5, chess.PAWN, B):
        return "opp_exchange"
    if wp(chess.C4) and wp(chess.D4) and wn(chess.F3):
        return "opp_slav_main"
    if wp(chess.D4) and _has(b, chess.F4, chess.BISHOP, W) and not wn(chess.F3):
        return "opp_london"
    if wn(chess.F3) and (wn(chess.C3) or wp(chess.D3)) and not wp(chess.D4):
        return "opp_two_knights"
    return None  # shortcut: opp_gambit niet herkend, upgrade bij ticket 13


def _london_state(b: Board) -> str | None:
    """Toestand van zwart tegen het Londen-systeem van wit (spec 14, punt 3)."""
    bp = lambda sq: _has(b, sq, chess.PAWN, B)
    if _has(b, chess.H5, chess.KNIGHT, B) and _has(b, chess.F4, chess.BISHOP, W):
        return "opp_nh5"
    if bp(chess.E5):
        return "opp_e5_break"
    if _has(b, chess.B6, chess.QUEEN, B) and (bp(chess.C5) or not b.pawns & b.occupied_co[B] & chess.BB_FILE_C):
        return "opp_c5_qb6"
    if bp(chess.F5):
        return "opp_dutch"
    if bp(chess.G6) and (_has(b, chess.G7, chess.BISHOP, B) or bp(chess.D6)):
        return "opp_kid"
    if bp(chess.D5) and bp(chess.E6):
        return "opp_qgd"
    return None  # shortcut: opp_gambit niet herkend, upgrade bij ticket 13


def _qgd_state(b: Board) -> str | None:
    """Toestand van wit tegen het Damegambiet geweigerd van zwart (spec 15, punt 3).
    Prefix qgd_, behalve opp_center: dezelfde weging als bij het Engelse profiel."""
    wp = lambda sq: _has(b, sq, chess.PAWN, W)
    wb = lambda sq: _has(b, sq, chess.BISHOP, W)
    if wp(chess.E4):
        return "opp_center"
    if not wp(chess.C4) and not b.pawns & b.occupied_co[B] & chess.BB_FILE_E:
        return "qgd_exchange"  # cxd5 exd5: Carlsbad
    if wb(chess.G5) and _has(b, chess.F6, chess.KNIGHT, B):
        return "qgd_bg5"
    if wp(chess.G3) and wb(chess.G2):
        return "qgd_catalan"
    if not wp(chess.C4) and (wb(chess.F4) or wb(chess.D3)):
        return "qgd_system"
    return None  # shortcut: opp_gambit niet herkend, upgrade bij ticket 13


def _kid_state(b: Board) -> str | None:
    """Toestand van wit tegen het Koningsindisch van zwart (spec 16, punt 3). Prefix kid_.
    shortcut: opp_pirc_attack en opp_gambit niet herkend, upgrade bij ticket 13."""
    wp = lambda sq: _has(b, sq, chess.PAWN, W)
    wb = lambda sq: _has(b, sq, chess.BISHOP, W)
    if all(wp(sq) for sq in (chess.C4, chess.D4, chess.E4, chess.F4)):
        return "kid_four_pawns"
    if wp(chess.D5) and _has(b, chess.E5, chess.PAWN, B):
        return "kid_closed"
    if wp(chess.F3) and wb(chess.E3):
        return "kid_saemisch"
    if all(wp(sq) for sq in (chess.C4, chess.D4, chess.E4)):
        return "kid_classical"
    if wp(chess.G3) and wb(chess.G2):
        return "kid_fianchetto"
    if not wp(chess.C4) and (wb(chess.F4) or wb(chess.G5)):
        return "kid_system"
    return None


def _c3_state(b: Board) -> str | None:
    """Toestand van zwart tegen het c3-systeem van wit (spec 17, punt 3). Prefix c3_.
    shortcut: opp_iqp, opp_center_break en opp_gambit niet herkend, upgrade bij ticket 13."""
    bp = lambda sq: _has(b, sq, chess.PAWN, B)
    if bp(chess.C5) and bp(chess.D5):
        return "c3_sic_d5"
    if bp(chess.C5) and _has(b, chess.F6, chess.KNIGHT, B):
        return "c3_sic_nf6"
    return None


def opponent_state(board: Board, color: bool) -> str | None:
    """Toestand van de tegenstander, uit de pionnen en stukken afgeleid. Het
    Engelse profiel kent vijf toestanden, het Italiaanse wit (zes) staat apart.
    shortcut: zwart tegen de Italiaanse opening kent geen toestanden, upgrade bij ticket 13."""
    kind = active_profile(board, color)
    if kind == "italian":
        return _italian_state(board)
    if kind == "italian_black":
        return None
    if kind == "caro_black":
        return _caro_state(board)
    if kind == "french_black":
        return _french_state(board)
    if kind == "sicilian_black":
        return _sicilian_state(board)
    if kind == "london":
        return _london_state(board)
    if kind == "qgd_black":
        return _qgd_state(board)
    if kind == "kid_black":
        return _kid_state(board)
    if kind == "c3":
        return _c3_state(board)
    if kind == "catalan":
        return _catalan_state(board)
    if kind == "classic":
        return None  # shortcut: geen toestanden tegenover de tegenstander, upgrade bij ticket 13
    b = _as_white(board, color)  # de tegenstander is nu zwart
    pawn = lambda sq: _has(b, sq, chess.PAWN, B)
    if pawn(chess.D5) and pawn(chess.E5):
        return "opp_center"
    if pawn(chess.D5):
        return "opp_d5"
    if pawn(chess.E5):
        return "opp_reversed"
    if pawn(chess.C5):
        return "opp_symmetric"
    if pawn(chess.H5) or pawn(chess.B5) or pawn(chess.A5):
        return "opp_flank"
    return None


def weights_for(state: str | None) -> dict[str, float]:
    factors = cfg.STATE_FACTORS.get(state, {})
    return {k: w * factors.get(k, 1.0) for k, w in cfg.GENERAL.items()}


def _pressure(board: Board, color: bool, state: str | None) -> float:
    if state == "opp_two_knights" and color == W:
        return cfg.E4_DEFENDED_BONUS * board.is_attacked_by(W, chess.E4)  # wit; e4 moet gedekt blijven
    if state not in cfg.STATE_PRESSURE:
        return 0.0
    bonus, squares = cfg.STATE_PRESSURE[state]
    b = _as_white(board, color)
    target = chess.SquareSet(squares)
    minors = b.pieces(chess.KNIGHT, W) | b.pieces(chess.BISHOP, W)
    return bonus * min(2, sum(1 for sq in minors if b.attacks(sq) & target))


# ----------------------------------------------------------------- zet kiezen
def move_score(board: Board, move: Move, profiles: tuple[str, ...] | None = None) -> float:
    color = board.turn
    after = board.copy(stack=False)
    after.push(move)
    state = opponent_state(after, color)
    weights = weights_for(state)
    features = general_features(after, color)
    general = sum(weights[k] * v for k, v in features.items())
    return general + profile_score(after, color, profiles) + _pressure(after, color, state)


def rank_moves(board: Board, profiles: tuple[str, ...] | None = None) -> list[tuple[Move, float]]:
    """Alle legale zetten, beste eerst. De veiligheidscontrole doet de agent.
    `profiles` beperkt de profielscore tot die families (bv. bij zet 1)."""
    scored = [(m, move_score(board, m, profiles)) for m in board.legal_moves]
    return sorted(scored, key=lambda item: -item[1])


# ------------------------------------------------------- einde van de opening
def _material(b: Board) -> int:
    return sum(
        VALUES[pt] * len(b.pieces(pt, c))
        for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
        for c in (W, B)
    )


def _tension(b: Board, lenient: bool = False) -> bool:
    """Een stuk staat onder aanval door een minder waardevol stuk of is
    onbeschermd. Benadering van 'SEE > 0'; pionnen tellen niet mee."""
    for color in (W, B):
        for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            for sq in b.pieces(pt, color):
                attackers = b.attackers(not color, sq)
                if attackers and (
                    min(VALUES[b.piece_type_at(a)] for a in attackers) < VALUES[pt]
                    or (not lenient and not b.is_attacked_by(color, sq))
                ):
                    return True
    return False


def _connected(b: Board, color: bool) -> bool:
    back = 0 if color == W else 7
    rooks = [sq for sq in b.pieces(chess.ROOK, color) if chess.square_rank(sq) == back]
    return len(rooks) == 2 and not (chess.between(*rooks) & b.occupied)


def _setup_done(b: Board) -> bool:
    """Trigger E: beide kanten gerokeerd of zonder recht, genoeg stukken uit, torens verbonden."""
    return (
        all(_castled(b, c) or not b.has_castling_rights(c) for c in (W, B))
        and _developed(b, W) + _developed(b, B) >= cfg.MIN_DEVELOPED
        and _connected(b, W)
        and _connected(b, B)
    )


def _profile_done(pos: Board, color: bool) -> bool:
    """Doelen 1 tot en met 5 van de Engelse opstelling zijn behaald."""
    kind = active_profile(pos, color)
    if kind in ("english", "english_black"):
        f = _english_flags(pos if kind == "english" else pos.mirror(), 0)
        return all(f[k] for k in ("c4", "c3", "g3", "g2", "f3", "castled"))
    if kind == "italian":
        f = _italian_flags(pos, 0)
        return all(f[k] for k in ("e4", "f3", "bishop", "c3", "d3", "castled", "d2_or_e1"))
    if kind == "italian_black":
        f = _italian_black_flags(pos, 0)
        return all(f[k] for k in ("e5", "f6", "nc6", "bishop", "d6", "castled"))
    if kind == "caro_black":
        f = _caro_flags(pos, 0)
        return all(f[k] for k in ("c6", "d5", "bishop", "e6", "knight", "second_piece"))
    if kind == "french_black":
        f = _french_flags(pos, 0)
        return all(f[k] for k in ("e6", "d5", "knight", "c5", "second_piece", "castled"))
    if kind == "sicilian_black":
        f = _sicilian_flags(pos, 0)
        return all(f[k] for k in ("c5", "f6", "center", "knight", "bishop", "castled"))
    if kind == "london":
        f = _london_flags(pos, 0)
        f["f3"] = f["f3"] or _has(pos, chess.E5, chess.KNIGHT, W)  # Pf3-e5 (fase-2-plan) breekt de basisopstelling niet
        return all(f[k] for k in ("d4", "bishop", "f3", "e3", "c3", "light_bishop", "nd2", "castled"))
    if kind == "qgd_black":
        f = _qgd_flags(pos, 0)
        return all(f[k] for k in ("d5", "e6", "f6", "bishop", "castled", "second"))
    if kind == "kid_black":
        f = _kid_flags(pos, 0)
        return all(f[k] for k in ("f6", "g6", "g7", "castled", "d6", "break"))
    if kind == "c3":
        f = _c3_flags(pos, 0)
        return all(f[k] for k in ("e", "c3", "d4", "f3", "bishop", "castled"))
    if kind == "catalan":
        f = _catalan_flags(pos, 0)
        return all(f[k] for k in ("d4", "c4", "g3", "g2", "f3", "castled"))
    if kind == "classic":
        return all(_classic_flags(pos, 0).values())
    return False


def _trigger(b: Board, color: bool, family: str | None, goals_ply: int | None) -> str | None:
    p = ply(b)
    if p >= cfg.MAX_PLY_BY_FAMILY.get(family, cfg.MAX_PLY):
        return "A"
    if _material(b) <= cfg.MATERIAL_END * START_VALUE:
        return "B"
    if not b.queens:
        return "C"
    if _tension(b, family in cfg.TENSION_LENIENT_FAMILIES):
        return "D"
    if _setup_done(b):
        return "E"
    if family == "sicilian" and _castled(b, W) and _castled(b, B) and (
        (chess.square_file(b.king(W)) < 4) != (chess.square_file(b.king(B)) < 4)
    ):
        return "H"  # tegengestelde rokade: direct tactisch
    if family:
        if family == "catalan" and _has(b, chess.E4, chess.PAWN, W):
            return "G"  # de breuk e4 is uitgevoerd (voor F: de c-pion is dan meestal al geruild)
        # Catalaans: met ...dxc4 op het bord is het pionverlies tijdelijk, F pas als dat teruggewonnen is
        if (b.pawns & CENTER_FILES).bit_count() < cfg.F_MIN_CENTER_PAWNS.get(family, 6) and not (family == "catalan" and _has(b, chess.C4, chess.PAWN, B)):
            return "F"  # pionruil in het centrum
        if family == "english" and not (b.pawns & b.occupied_co[color] & chess.BB_FILE_C):
            return "G"  # eigen c-pion geruild
        if family == "italian" and not b.pawns & chess.BB_FILE_E:
            return "G"  # open e-lijn (valt in de praktijk samen met F)
        if family == "caro" and not (b.pawns & b.occupied_co[B] & chess.BB_FILE_C):
            return "G"  # c-pion geruild (...c5-breuk of ...cxd5)
        if family == "french" and not (b.pawns & b.occupied_co[B] & chess.BB_FILE_F):
            return "G"  # f-pion geruild (...f6-breuk); andere ruilen op c, d en e zijn F
        if family == "london" and _has(b, chess.F4, chess.PAWN, W):
            return "G"  # plan gekozen: f4 gespeeld (het gedekte paard op e5 is fase-2-doel, spec 19)
        if family == "kid" and p >= cfg.KID_H_FROM_PLY and all(
            _has(b, sq, chess.PAWN, c) for sq, c in ((chess.F5, B), (chess.E5, B), (chess.E4, W))
        ):
            return "H"  # pionstorm: ...f5 in een gesloten centrum, tactisch
        if goals_ply is not None and p >= goals_ply + cfg.EXTRA_PLIES_AFTER_GOALS_BY_FAMILY.get(family, cfg.EXTRA_PLIES_AFTER_GOALS):
            return "I" if family in ("sicilian", "london", "qgd", "kid", "c3", "classic") else "H"  # opstelling klaar, nog 2 zetten
    return None


def _history(board: Board) -> list[Board]:
    pos = board.root()
    positions = [pos.copy(stack=False)]
    for move in board.move_stack:
        pos.push(move)
        positions.append(pos.copy(stack=False))
    return positions


def opening_end(board: Board, color: bool | None = None) -> str | None:
    """Letter van de trigger die de opening beëindigde, anders None.

    Vergrendeld: alle eerdere stellingen (uit `board.move_stack`) tellen mee,
    dus de opening komt nooit terug. shortcut: zonder zettenlijst (FEN) kan
    alleen de huidige stelling beoordeeld worden; upgrade: de FEN-start meegeven.
    """
    color = board.turn if color is None else color
    family, goals_ply = None, None
    for pos in _history(board):
        kind = active_profile(pos, color)
        family = FAMILY[kind] if kind else family
        if goals_ply is None and _profile_done(pos, color):
            goals_ply = ply(pos)
        trigger = _trigger(pos, color, family, goals_ply)
        if trigger:
            return trigger
    return None


def is_opening(board: Board, color: bool | None = None) -> bool:
    return opening_end(board, color) is None
