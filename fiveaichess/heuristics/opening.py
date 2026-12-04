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
FAMILY = {
    "english": "english", "english_black": "english", "reversed": "english",
    "italian": "italian", "italian_black": "italian", "caro_black": "caro",
    "french_black": "french", "sicilian_black": "sicilian",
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
    exchange = bp(chess.D5) and not black_pawns & chess.BB_FILE_E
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


def _kind(board: Board, color: bool) -> str | None:
    if color == W:
        pawn = lambda sq: _has(board, sq, chess.PAWN, W)
        if pawn(chess.C4) and not pawn(chess.D4) and not pawn(chess.E4):
            return "english"
        # shortcut: na 1.e4 (ply 1) telt het profiel al, voordat zwart ...e5 speelde
        if pawn(chess.E4) and not pawn(chess.C4) and (
            _has(board, chess.E5, chess.PAWN, B) or ply(board) <= 1
        ):
            return "italian"
        return None
    if _caro(board):
        return "caro_black"
    if _french(board):
        return "french_black"
    if _sicilian(board):
        return "sicilian_black"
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
    (zwart tegen 1.c4), 'italian' (wit na e4 en ...e5), 'italian_black' (zwart na e4 e5)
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
    else:
        return 0.0
    return sum(weights[k] for k, on in flags.items() if on and k in weights)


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


def _tension(b: Board) -> bool:
    """Een stuk staat onder aanval door een minder waardevol stuk of is
    onbeschermd. Benadering van 'SEE > 0'; pionnen tellen niet mee."""
    for color in (W, B):
        for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            for sq in b.pieces(pt, color):
                attackers = b.attackers(not color, sq)
                if attackers and (
                    min(VALUES[b.piece_type_at(a)] for a in attackers) < VALUES[pt]
                    or not b.is_attacked_by(color, sq)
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
    return False


def _trigger(b: Board, color: bool, family: str | None, goals_ply: int | None) -> str | None:
    p = ply(b)
    if p >= cfg.MAX_PLY:
        return "A"
    if _material(b) <= cfg.MATERIAL_END * START_VALUE:
        return "B"
    if not b.queens:
        return "C"
    if _tension(b):
        return "D"
    if _setup_done(b):
        return "E"
    if family == "sicilian" and _castled(b, W) and _castled(b, B) and (
        (chess.square_file(b.king(W)) < 4) != (chess.square_file(b.king(B)) < 4)
    ):
        return "H"  # tegengestelde rokade: direct tactisch
    if family:
        if (b.pawns & CENTER_FILES).bit_count() < 6:
            return "F"  # pionruil in het centrum
        if family == "english" and not (b.pawns & b.occupied_co[color] & chess.BB_FILE_C):
            return "G"  # eigen c-pion geruild
        if family == "italian" and not b.pawns & chess.BB_FILE_E:
            return "G"  # open e-lijn (valt in de praktijk samen met F)
        if family == "caro" and not (b.pawns & b.occupied_co[B] & chess.BB_FILE_C):
            return "G"  # c-pion geruild (...c5-breuk of ...cxd5)
        if family == "french" and not (b.pawns & b.occupied_co[B] & chess.BB_FILE_F):
            return "G"  # f-pion geruild (...f6-breuk); andere ruilen op c, d en e zijn F
        if goals_ply is not None and p >= goals_ply + cfg.EXTRA_PLIES_AFTER_GOALS:
            return "I" if family == "sicilian" else "H"  # opstelling klaar, nog 2 zetten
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
