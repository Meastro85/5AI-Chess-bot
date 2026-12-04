"""Beginwaarden voor de openingsheuristic (ticket 9).

Alles hier is een prior: later te kalibreren (spec 2) of bij te sturen door
het netwerk (ticket 13). Niets in de code mag een gewicht hardcoden.
"""
import json
import os
from pathlib import Path
from types import MappingProxyType

import chess

# --- einde van de openingsfase (spec 2)
MAX_PLY = 24  # trigger A: harde grens (zet 12), vangnet
MATERIAL_END = 0.9  # trigger B: totale stukwaarde <= 90% van de start (78)
MIN_DEVELOPED = 4  # trigger E: lichte stukken ontwikkeld, beide kanten samen
EXTRA_PLIES_AFTER_GOALS = 4  # trigger H: 2 extra zetten nadat de opstelling klaar is
CASTLE_BEFORE_PLY = 14  # doel 5: rokade vóór ply 14

# --- keuze van de zet
WHITE_PROFILES = ("english", "italian")  # als wit kiest de bot bij zet 1 willekeurig een profiel
BLACK_VS_E4 = ("italian", "caro", "french", "sicilian")  # als zwart tegen 1.e4: ...e5, ...c6, ...e6 of ...c5
EQUAL_TOLERANCE = 0.25  # zetten binnen deze marge van de beste score zijn gelijk (willekeur)
SAFETY_MARGIN = 0.5  # veiligheid: max. verlies (pionnen) t.o.v. de beste zet na 2 plies

# --- algemene features (per kleur, na de zet)
GENERAL = {
    "center_pawns": 0.5,  # eigen pionnen op d4, e4, d5, e5
    "center_control": 0.2,  # aantal van die velden dat we aanvallen
    "development": 0.4,  # eigen ontwikkelde lichte stukken min die van de tegenstander
    "early_queen": -1.0,  # dame eruit vóór 2 lichte stukken ontwikkeld zijn
    "castled": 1.0,
    "lost_castling": -0.5,  # rokaderecht kwijt zonder gerokeerd te hebben
}

# --- Engelse opening, wit (spec 1, punt 3). g3 en Bg2 krijgen elk de helft van
# de gezamenlijke 2,0, zodat er een gradient is naar de fianchetto.
ENGLISH_GOALS = {
    "c4": 3.0,
    "c3": 2.0,
    "g3": 1.0,
    "g2": 1.0,
    "f3": 1.5,
    "castled": 0.5,
    "d3_or_e3": 1.0,
    "open_diagonal": 1.0,
}
ENGLISH_PENALTIES = {
    "blocked_bishop": -1.0,  # eigen pion op e4/f3 voor Bg2
    "weakened_wing": -1.0,  # h- of f-pion verplaatst na de fianchetto
}

# --- omgekeerd (zwart tegen 1.c4), in zwarte coördinaten
REVERSED_GOALS = {"e5": 3.0, "c6": 2.0, "f6": 1.5, "d5_or_g6": 1.0, "castled": 0.5}

# --- Italiaanse opening (spec 3). Wit: e4, Pf3, Lc4 (of b3/a2), c3, d3, rokade, Pbd2 of Te1.
ITALIAN_GOALS = {
    "e4": 3.0,
    "f3": 2.0,
    "bishop": 2.0,
    "c3": 1.0,
    "d3": 1.0,
    "castled": 0.5,
    "d2_or_e1": 1.0,
}
ITALIAN_BLACK_GOALS = {"e5": 3.0, "f6": 2.0, "nc6": 1.0, "bishop": 2.0, "d6": 1.0, "castled": 0.5}
ITALIAN_PENALTIES = {
    "early_ng5": -1.5,  # paard naar g5 (zwart g4) vóór 3 lichte stukken ontwikkeld zijn
    "d4_without_c3": -1.0,  # alleen wit
    "early_wing_pawn": -0.5,  # h3/a4 (zwart h6) vóór 3 lichte stukken ontwikkeld zijn
}
E4_DEFENDED_BONUS = 1.0  # opp_two_knights: e4 moet verdedigd blijven

# --- Caro-Kann (spec 4), alleen zwart: c6 + d5, loper naar buiten vóór ...e6.
CARO_GOALS = {"c6": 3.0, "d5": 3.0, "bishop": 2.0, "e6": 1.5, "knight": 2.0, "second_piece": 1.0, "castled": 0.5}
CARO_CASTLE_BEFORE_PLY = 16
CARO_PENALTIES = {
    "early_e6": -1.0,  # ...e6 terwijl de lichtveldige loper nog op c8 staat
    "wing_pawn": -0.5,  # h-, g- of a-pion verplaatst vóór de basis (doelen 1 tot en met 5) klaar is
    "bishop_trapped": -1.0,  # loper op f5 aangevallen zonder vrij terugtrekveld (g6, g4, d7)
    "f6_or_b5": -0.5,
}

# --- Frans (spec 5), alleen zwart: e6 + d5, pionbreuk ...c5, plan voor de loper op c8.
FRENCH_GOALS = {"e6": 3.0, "d5": 3.0, "knight": 2.0, "c5": 2.0, "second_piece": 1.0, "castled": 0.5, "bishop_plan": 0.5}
FRENCH_CASTLE_BEFORE_PLY = 16
FRENCH_PENALTIES = {
    "dxe4": -0.5,  # centrum opgeven; de zoeker en de veiligheidscontrole beslissen of de ruil zinvol is
    "wing_pawn": -0.5,  # h-, g- of a-pion verplaatst vóór de basis (doelen 1 tot en met 5) klaar is
    "f_pawn": -1.0,  # ...f5 of ...f6 vóór de basis klaar is
    "bishop_stuck": -0.5,  # loper nog op c8 na ply 16 zonder ...b6
}

# --- Siciliaans (spec 6), alleen zwart: ...c5, ...Pf6, steun in het centrum, snel rokeren.
SICILIAN_GOALS = {"c5": 3.0, "f6": 2.0, "center": 2.0, "knight": 2.0, "bishop": 1.0, "castled": 1.0, "counterplay": 0.5}
SICILIAN_CASTLE_BEFORE_PLY = 16
SICILIAN_PENALTIES = {
    "d5_early": -0.5,  # ...d5 vóór de basis (doelen 1 tot en met 5) klaar is
    "e5_early": -0.5,  # ...e5 zonder ...Pc6 of ...d6 als voorbereiding
    "king_center": -1.5,  # koning nog in het centrum na ply 16 terwijl het centrum open is
    "wing_pawn": -0.5,  # ...h6 of ...g5 vóór de rokade
    "queen_grab": -1.0,  # ...Dxb2 met een ontwikkelingsachterstand
}

# --- reactie op de tegenstander (spec 1, punt 4): wijzigt de weging, niet de zetten
STATE_FACTORS = {
    "opp_center": {"center_pawns": 1.5, "center_control": 1.5, "development": 1.5},
    "opp_d5_break": {"development": 1.5},
    "opp_advance": {"development": 1.5, "center_pawns": 1.5},
    "opp_classical": {"development": 1.5},
    "opp_open": {"development": 1.5},
    "opp_alapin": {"center_pawns": 1.5, "development": 1.5},
    "opp_closed": {"center_pawns": 1.5},
    "opp_grand_prix": {"castled": 1.5, "lost_castling": 1.5},
    "opp_rossolimo": {"development": 1.5},
    "opp_attack": {"castled": 1.5, "lost_castling": 1.5},
    "fr_advance": {"center_control": 1.5},  # druk op d4 via ...c5
    "fr_tarrasch": {"development": 1.5},
    "fr_winawer": {"castled": 1.5, "lost_castling": 1.5},  # koningsveiligheid
    "fr_kingside_attack": {"castled": 1.5, "lost_castling": 1.5},
}
# bonus per eigen licht stuk dat deze velden aanvalt (maximaal 2 stukken)
STATE_PRESSURE = {
    "opp_d5": (1.0, (chess.D5,)),
    "opp_reversed": (0.5, (chess.D5, chess.E5)),
}


# --- middenspel-evaluatie (ticket 10, spec middle/02): beginwaarden in centipion
MG_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900}
MG_TEMPO = 10  # voordeel van de speler aan zet
MG_PST = {chess.KNIGHT: 5, chess.BISHOP: 2}  # cp per stap naar het midden van het bord (formule i.p.v. tabel)
MG_MOBILITY_BASE = {chess.KNIGHT: 4, chess.BISHOP: 6, chess.ROOK: 7, chess.QUEEN: 14}
MG_ATTACKER_WEIGHT = {chess.KNIGHT: 2, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 5}
MG_KING_ATTACK_TABLE = (0, 0, 10, 25, 50, 80, 120)  # straf per totaalgewicht van de aanvallers (minstens twee)
MG_PASSED = {3: 20, 4: 35, 5: 60, 6: 100}  # bonus naar relatieve rang (index 3 = rang 4)
MG_PASSED_PROTECTED = 1.5
MG_KING_SAFETY_FULL_AT = 4000  # niet-pionmateriaal (beide kanten) waaronder de koningsveiligheid afneemt
# gewicht per kenmerk (de kenmerken zelf zijn aantallen of al cp); dit zijn de getallen die later bijgesteld worden
MG_WEIGHTS = {
    "material": 1.0, "bishop_pair": 30, "pst": 1.0,
    "shield": 10, "shield_missing": -15, "king_open_file": -20, "king_attack": -1.0,
    "king_center": -50, "king_defenders": 10,
    "mob_knight": 4, "mob_bishop": 5, "mob_rook": 2, "mob_queen": 1,
    "bad_rook": -10, "bad_knight": -15, "bad_bishop": -15,
    "doubled": -12, "isolated": -15, "isolated_queenside": -12, "backward": -10, "passed": 1.0, "chain": 5,
}
MG_KING_KEYS = ("shield", "shield_missing", "king_open_file", "king_attack", "king_center", "king_defenders")
MG_WEIGHTS = MappingProxyType(MG_WEIGHTS)  # alleen-lezen: de gewichten veranderen nooit tijdens het spelen


MG_DEFAULT = (MG_WEIGHTS, MG_TEMPO)  # v0, voor "geen"
ACTIEF_POINTER = Path(__file__).resolve().parents[2] / "data" / "gewichten" / "actief.json"


def load_mg_weights(path) -> None:
    """Zet MG_WEIGHTS en MG_TEMPO op de vastgezette gewichten uit een JSON van ticket 13 (sleutel "gewichten").
    "geen" zet de beginwaarden (v0) terug."""
    global MG_WEIGHTS, MG_TEMPO, MG_WEIGHTS_FILE
    if path == "geen":
        MG_WEIGHTS, MG_TEMPO = MG_DEFAULT
        MG_WEIGHTS_FILE = None
        return
    weights = json.loads(Path(path).read_text(encoding="utf-8"))["gewichten"]
    if set(weights) != set(MG_WEIGHTS) | {"tempo"}:
        raise ValueError(f"{path}: de gewichten moeten precies de kenmerken van MG_WEIGHTS plus 'tempo' zijn")
    MG_TEMPO = weights["tempo"]
    MG_WEIGHTS = MappingProxyType({k: weights[k] for k in MG_WEIGHTS})
    MG_WEIGHTS_FILE = str(path)


def set_active_mg_weights(path) -> None:
    """Schrijf actief.json naast het gewichtenbestand: de bot laadt dat bestand voortaan standaard."""
    path = Path(path)
    (path.parent / "actief.json").write_text(json.dumps({"mg": path.name}), encoding="utf-8")


def weights_file_to_load(pointer=ACTIEF_POINTER) -> str | None:
    """Welk gewichtenbestand geldt: omgevingsvariabele ("geen" = v0), dan actief.json, dan v0 (None)."""
    env = os.getenv("FIVEAICHESS_MG_WEIGHTS")
    if env:
        return None if env == "geen" else env
    pointer = Path(pointer)
    if not pointer.is_file():
        return None
    try:
        return str(pointer.parent / json.loads(pointer.read_text(encoding="utf-8"))["mg"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f'{pointer}: verwacht {{"mg": "mg_weights_v<n>.json"}}') from e


# zonder bestand gelden de beginwaarden hierboven (v0); de variabele zorgt dat ook workers van play_match het bestand laden
MG_WEIGHTS_FILE = weights_file_to_load()
if MG_WEIGHTS_FILE:
    load_mg_weights(MG_WEIGHTS_FILE)


# --- eindspel-evaluatie (ticket 11, spec end_game/01 en 02): beginwaarden in centipion
EG_PHASE_WEIGHTS = {chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4}  # startwaarde 24
EG_BLEND_FROM = 0.45  # boven deze fasewaarde telt alleen het middenspel
EG_BLEND_TO = 0.25  # onder deze fasewaarde telt alleen het eindspel; ertussen lineair ingeblend
TIME_FACTOR_MG = 1.5  # vermenigvuldiger op het zetbudget bij klok, middenspel (ticket 6, uitbreiding; beginwaarde, nog te kalibreren)
TIME_FACTOR_EG = 1.2  # idem, eindspel; ertussen lineair
EG_VALUES = {chess.PAWN: 120, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900}
EG_TEMPO = 10
EG_KING_CENTRE = 10  # per stap naar het midden (omgekeerd aan het middenspel)
EG_PASSED = {3: 25, 4: 45, 5: 80, 6: 140}  # bonus naar relatieve rang (index 3 = rang 4)
EG_PASSED_PROTECTED = 1.5
EG_PASSED_KING_FAR = 1.25  # vermenigvuldiger als de vijandelijke koning ver van het promotieveld staat
EG_KING_FAR_DISTANCE = 3
EG_KING_NEAR_PASSED = 10  # per stap dichterbij (afstand 7 min de afstand)
EG_ROOK_BEHIND_PASSED = 30
EG_ROOK_SEVENTH = 30
EG_DOUBLED, EG_ISOLATED, EG_BACKWARD = -15, -20, -15
EG_MOBILITY_FACTOR = 0.5  # van het middenspelgewicht
EG_MOPUP_EDGE = 10  # per stap dat de verliezende koning verder van het midden staat
EG_MOPUP_KINGS = 10  # per stap dat de koningen dichter bij elkaar staan (spec: 4; met 4 won de bot K+T niet betrouwbaar op diepte 3)
EG_OPPOSITE_BISHOPS = 0.3  # schaal bij lopers van ongelijke kleur (0,5 bij twee of meer pionnen verschil)
EG_OPPOSITE_BISHOPS_2PAWNS = 0.5
EG_QUEEN_VS_PAWN = 0.2  # dame tegen pion op de 7e rij (a, c, f, h) met de verdedigende koning ernaast
EG_REPETITION_WINNING = 30  # straf voor de kant die wint bij een herhaalde stelling
EG_REPETITION_LOSING = 20  # bonus voor de kant die verliest
