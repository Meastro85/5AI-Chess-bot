"""Beginwaarden voor de openingsheuristic (ticket 9).

Alles hier is een prior: later te kalibreren (spec 2) of bij te sturen door
het netwerk (ticket 13). Niets in de code mag een gewicht hardcoden.
"""
import json
import os
import sys
from pathlib import Path
from types import MappingProxyType

import chess

from fiveaichess.heuristics.gewichten_json import read_model

# --- einde van de openingsfase (spec 2)
MAX_PLY = 24  # trigger A: harde grens (zet 12), vangnet
MATERIAL_END = 0.9  # trigger B: totale stukwaarde <= 90% van de start (78)
MIN_DEVELOPED = 4  # trigger E: lichte stukken ontwikkeld, beide kanten samen
EXTRA_PLIES_AFTER_GOALS = 4  # trigger H: 2 extra zetten nadat de opstelling klaar is
# spec 19: de openingsfase verlengen naar ~10 zetten
EXTRA_PLIES_AFTER_GOALS_BY_FAMILY = {  # familie -> extra plies nadat de basisdoelen gehaald zijn (fase 2: ~4 zetten)
    "london": 8, "catalan": 8, "italian": 8, "kid": 8, "caro": 8, "qgd": 8,
    "classic": 8, "english": 8, "c3": 8, "french": 8, "sicilian": 8,  # spec 20
}
F_MIN_CENTER_PAWNS = {  # trigger F: pionnen op c-, d- en e-lijn (start 6); 4 = pas de tweede centrumruil beëindigt
    "caro": 4, "sicilian": 4, "french": 4, "catalan": 4, "qgd": 4, "classic": 4,
}
TENSION_LENIENT_FAMILIES = ("caro", "sicilian", "french", "catalan", "qgd", "london", "classic", "c3")  # trigger D: onbeschermd telt niet
PLAN_UNTIL_PLY = 20  # fase-2-doelen tellen tot en met deze ply
KID_H_FROM_PLY = 20  # ...f5 in een gesloten centrum beëindigt de opening pas vanaf deze ply
# Fase-2-doelen (spec 19, punt 5): tellen pas als de basisdoelen gehaald zijn en tot PLAN_UNTIL_PLY.
# Som per profiel <= 3,0, elk doel <= 1,5. Priors uit MCO-15 en standaardtheorie, niet met Stockfish geverifieerd.
PLANS = {
    "london": {"ne5": 1.5, "bd3_queen": 0.5, "rook_open": 0.5},
    "catalan": {"c4_pressure": 1.0, "c4_regained": 1.0, "a4_pawn": 0.5, "rook_d1_c1": 0.5},
    "italian": {"bb3": 0.5, "h3": 0.5, "nbd2": 1.0},
    "italian_black": {"a6_ba7": 1.0, "h6": 0.5},
    "kid_black": {"ne7_after_d5": 1.0, "nd7": 0.5, "f5_storm": 1.5},
    "caro_black": {"nd7_nf6": 1.0, "be7_after_bf5": 0.5},
    "qgd_black": {"nbd7_c6": 1.0, "capablanca": 1.0},
    # spec 20: som <= 3,0 per profiel, elk doel <= 1,5; ook hier priors (MCO-15)
    "classic": {  # de vlaggen zijn per toestand (open Siciliaans, Caro, KID, Frans) uitgesloten
        "be3_f3_qd2": 1.5, "castle_long": 0.5, "be2_f4": 0.5,
        "ng3_h4": 1.0, "qd3_trade": 0.5,
        "center_hold": 1.0, "d5_or_ne1": 1.0, "be3_qd2": 0.5,
        "bg5_e5": 1.0, "f4_qd2": 0.5,
    },
    "french_black": {"qb6_nc6_pressure": 0.75, "ne7_nf5": 0.75, "bxc3_qc7": 1.0, "bd7_nbc6": 0.5},
    "sicilian_black": {"nbd7_qc7": 1.0, "be6_with_e5": 0.5, "b5_a6": 1.0, "rook_c8": 0.5},
    "english": {"rb1_b4": 1.0, "nd5_outpost": 1.0, "d3_with_g3": 0.5, "a3_prophylaxis": 0.5},
    "c3": {"d4_recaptured": 1.0, "bishop_b3_d3": 0.5, "nc3_or_na3": 0.5, "h3": 0.5},
}
# wit-profiel "klassiek" (spec 20): e4 en d4 tegen Caro-Kann, Najdorf, KID en Frans. Alleen wit.
CLASSIC_GOALS = {"nc3": 1.0, "nf3": 1.0, "bishop": 1.0, "castled": 1.0}
CLASSIC_CASTLE_BEFORE_PLY = 18
CASTLE_BEFORE_PLY = 14  # doel 5: rokade vóór ply 14

# --- keuze van de zet
WHITE_PROFILES = ("english", "italian", "london")  # als wit kiest de bot bij zet 1 willekeurig een profiel
BLACK_VS_E4 = ("italian", "caro", "french", "sicilian")  # als zwart tegen 1.e4: ...e5, ...c6, ...e6 of ...c5
BLACK_VS_D4 = ("qgd", "kid")  # als zwart tegen 1.d4: ...d5 (spec 15) of ...Pf6 (spec 16)
EQUAL_TOLERANCE = 0.25  # zetten binnen deze marge van de beste score zijn gelijk (willekeur)
SAFETY_MARGIN = float(os.getenv("FIVEAICHESS_SAFETY_MARGIN", "0.5"))  # veiligheid: max. verlies (pionnen) t.o.v. de beste zet na 2 plies; spec 10: te kalibreren
ZOEK_SNEL = os.getenv("FIVEAICHESS_ZOEK_SNEL", "1") == "1"  # spec zoeklus snelheid stap 2: niet schudden in de boom, zetten pas sorteren als nodig (standaard aan; 0 = oude zoeklus)
QS_PAT_CONTROLE = os.getenv("FIVEAICHESS_QS_PAT", "1") == "1"  # spec 12 stap 5b: pat controleren in de quiescence (0 = overslaan, sneller)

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

# --- Londen-systeem (spec 14), alleen wit: d4, Lf4 vóór e3, Pf3, e3, c3, Ld3, Pbd2, rokade.
LONDON_GOALS = {
    "d4": 3.0, "bishop": 2.0, "f3": 2.0, "e3": 1.0, "c3": 1.0,
    "light_bishop": 1.0, "nd2": 1.0, "castled": 0.5, "retreat": 0.5,
}
LONDON_CASTLE_BEFORE_PLY = 16
LONDON_MAX_PLY = 26  # gesloten opening: trigger A later dan MAX_PLY (spec 2, punt 5)
LONDON_PENALTIES = {
    "early_e3": -1.0,  # e3 terwijl de donkerveldige loper nog op c1 staat
    "nc3_before_c3": -0.5,  # paard op c3 blokkeert de c-pion
    "b2_hangs": -0.5,  # pion b2 aangevallen door de zwarte dame en niet gedekt; de veiligheidscontrole beslist
    "wing_pawn": -0.5,  # a4, g4 of h4 vóór de basis (doelen 1 tot en met 4) klaar is
}

# --- Damegambiet geweigerd (spec 15), alleen zwart: d5 + e6, Pf6, Le7, rokade, breuk ...c5/...e5.
QGD_GOALS = {
    "d5": 3.0, "e6": 2.5, "f6": 2.0, "bishop": 1.5, "castled": 0.5,
    "second": 1.0, "break": 1.0, "bishop_plan": 0.5,
}
QGD_CASTLE_BEFORE_PLY = 16
QGD_BISHOP_STUCK_PLY = 18
QGD_PENALTIES = {
    "e5_early": -0.5,  # ...e5 aangevallen en niet gedekt
    "pinned_f6": -0.5,  # Lg5 pent Pf6 zonder Le7 of ...h6
    "wing_pawn": -0.5,  # ...g5 of ...h5 (of g-pion weg) vóór de basis klaar is; één ...h6 mag
    "bishop_stuck": -0.5,  # loper nog op c8 na ply 18 zonder ...b6
}
# --- Koningsindisch (spec 16), alleen zwart: Pf6, g6 + Lg7, rokade, d6 en een pionbreuk (...e5 of ...c5).
KID_GOALS = {"f6": 2.0, "g6": 1.25, "g7": 1.25, "castled": 1.0, "d6": 1.5, "break": 2.0, "second": 1.0, "diagonal": 1.0}
KID_CASTLE_BEFORE_PLY = 14
KID_NO_BREAK_PLY = 18  # geen breuk na deze ply: passief
KID_KING_CENTER_PLY = 14
KID_PENALTIES = {
    "no_break": -1.0,  # geen ...e5, ...c5 of ...f5 na ply 18
    "wing_pawn": -0.5,  # ...h6, ...h5 of ...g5 vóór de breuk
    "bishop_traded": -1.0,  # donkerveldige loper geruild terwijl g6 staat: zwakke velden f6 en h6
    "king_center": -1.0,  # koning in het centrum na ply 14
}
KI_PIRC_ACTIEF = False  # 1.e4 d6 2.d4 Pf6 (Pirc) ook als Koningsindisch behandelen; spec 16: standaard uit
# --- c3-systeem (spec 17), alleen wit na 1.e4 met ...c5, ...e6 of ...c6: e4, c3, d4, Pf3, loper, rokade.
C3_GOALS = {"e": 3.0, "c3": 2.0, "d4": 2.5, "f3": 2.0, "bishop": 1.0, "castled": 0.5, "advance": 1.0}
C3_CASTLE_BEFORE_PLY = 16
C3_PENALTIES = {
    "nc3_before_c3": -1.0,  # paard op c3 in plaats van de pion
    "d4_weak": -1.0,  # d4 met minder verdedigers dan aanvallers; de veiligheidscontrole beslist
    "e5_loose": -0.5,  # e5 zonder pion op d4
    "wing_pawn": -0.5,  # a4 of g4 vóór de basis (doelen e, c3, d4, Pf3) klaar is
}
# gesloten openingen (spec 2, punt 5): trigger A later dan MAX_PLY
# --- Catalaans (spec 18), alleen wit: d4, c4, g3 + Lg2, Pf3, vrije diagonaal, rokade, damevleugel.
CATALAN_GOALS = {
    "d4": 3.0, "c4": 2.0, "g3": 1.0, "g2": 1.0, "f3": 1.5, "open_diagonal": 1.0, "castled": 0.5, "queenside": 1.0,
}
CATALAN_CASTLE_BEFORE_PLY = 14
CATALAN_C1_STUCK_PLY = 18
CATALAN_PAWN_BEHIND_PLY = 20  # pionverlies na ...dxc4 is tot dan tijdelijk
CATALAN_PENALTIES = {
    "blocked_bishop": -1.0,  # eigen pion op f3/e4 voor Lg2, zonder Pf3 en rokade
    "weakened_wing": -1.0,  # h- of f-pion verplaatst na de fianchetto
    "c1_stuck": -0.5,  # loper c1 na ply 18 zonder plan: d2 bezet en geen b3
    "pawn_behind": -0.5,  # na ply 20 een pion achter zonder ontwikkelingsvoorsprong
}
MAX_PLY_BY_FAMILY = {"london": LONDON_MAX_PLY, "qgd": 26, "catalan": 26}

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
    "opp_e5_break": {"center_pawns": 1.5, "center_control": 1.5, "development": 1.5},  # Londen: ...e5
    "opp_c5_qb6": {"development": 1.5},  # Londen: ontwikkelen om b2 en d4 te dekken
    "qgd_exchange": {"development": 1.5},  # Carlsbad: de c8-loper komt vrij
    "qgd_bg5": {"development": 1.5},  # Le7 om de pen op te heffen
    "qgd_catalan": {"center_pawns": 1.5},  # d5 en b7 houden
    "qgd_system": {"center_control": 1.5},  # breuk ...c5 tegen Londen/Colle/Torre
    "kid_classical": {"center_control": 1.5},  # breuk ...e5
    "kid_closed": {"center_pawns": 1.5},  # ruimte; ...f5 is het plan
    "kid_four_pawns": {"development": 1.5, "center_control": 1.5},  # snel tegenspel
    "kid_saemisch": {"castled": 1.5, "lost_castling": 1.5},  # koningsveiligheid
    "kid_system": {"center_control": 1.5},  # ...e5 met tempo op de loper
    "c3_sic_nf6": {"center_pawns": 1.5, "development": 1.5},  # e5 met tempo
    "c3_sic_d5": {"development": 1.5},  # ontwikkelen met tempo op de dame
    "cat_open": {"development": 1.5},  # ...dxc4: ontwikkelen en de pion terugwinnen
    "cat_closed": {"center_pawns": 1.5},  # e4 voorbereiden
    "cat_bb4": {"development": 1.5},
    "cat_slav": {"center_pawns": 1.5},
    "cat_fianchetto": {"center_control": 1.5},
    "cat_benoni": {"center_pawns": 1.5},  # ruimte, d5
}
# bonus per eigen licht stuk dat deze velden aanvalt (maximaal 2 stukken)
STATE_PRESSURE = {
    "opp_d5": (1.0, (chess.D5,)),
    "opp_reversed": (0.5, (chess.D5, chess.E5)),
    "opp_kid": (0.5, (chess.E5,)),  # Londen tegen ...g6/...d6: e5 controleren tegen ...e5
    "opp_dutch": (0.5, (chess.E4,)),  # Londen tegen ...f5: druk op e4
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
# spec 10: de 15 kenmerken die zonder attacks_mask per stuk te berekenen zijn (de rest gaat naar de NNUE)
MG_CHEAP_KEYS = ("material", "bishop_pair", "pst", "bad_knight", "bad_rook", "doubled", "isolated", "isolated_queenside",
                 "backward", "passed", "chain", "shield", "shield_missing", "king_open_file", "king_center")
MG_FULL_KEYS = tuple(MG_WEIGHTS)  # spec 11: alle 23 kenmerken (de heuristiek van vóór spec 10)
MG_WEIGHTS = MappingProxyType(MG_WEIGHTS)  # alleen-lezen: de gewichten veranderen nooit tijdens het spelen


MG_DEFAULT = (MG_WEIGHTS, MG_TEMPO)  # v0, voor "geen"
MG_CORRECTION = None       # (rijen, bias, uit) van de MLP-correctie van ticket 13 fase 2a, of None (geen correctie)
MG_CORRECTION_FILE = None
MG_CNN = None              # CnnNet van ticket 13 fase 2b (alleen de diepte-uitvoer), of None
MG_CNN_FILE = None
MG_CNN_EVAL = os.getenv("FIVEAICHESS_MG_CNN_EVAL") == "1"
MG_FULL = os.getenv("FIVEAICHESS_MG_VOLLEDIG") == "1"  # middenspel met alle 23 kenmerken: de bot van vóór spec 10 (basislijn)  # cnn ook als evaluatie in elk blad (traag: ~2 ms per stelling)
COMPLEXITY_MIN, COMPLEXITY_MAX = 0.5, 2.0  # grenzen van de tijdsfactor uit de diepteschatting (te kalibreren met play_match)
ACTIEF_POINTER = Path(__file__).resolve().parents[1] / "gewichten" / "actief.json"


def load_mg_weights(path) -> None:
    """Zet MG_WEIGHTS en MG_TEMPO op de vastgezette gewichten uit een JSON van ticket 13 (sleutel "gewichten").
    "geen" zet de beginwaarden (v0) terug."""
    global MG_WEIGHTS, MG_TEMPO, MG_WEIGHTS_FILE
    if path == "geen":
        MG_WEIGHTS, MG_TEMPO = MG_DEFAULT
        MG_WEIGHTS_FILE = None
        return
    data = _read_json(path)
    if "gewichten" not in data or data.get("model", "lineair") != "lineair":  # bv. een correctiebestand
        raise ValueError(f"{path}: geen lineair gewichtenbestand; verwijs naar een mg_lineair_v<n>.json")
    weights = data["gewichten"]
    if set(weights) != set(MG_WEIGHTS) | {"tempo"}:
        raise ValueError(f"{path}: de gewichten moeten precies de kenmerken van MG_WEIGHTS plus 'tempo' zijn")
    MG_TEMPO = weights["tempo"]
    MG_WEIGHTS = MappingProxyType({k: weights[k] for k in MG_WEIGHTS})
    MG_WEIGHTS_FILE = str(path)


def _read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _pointer_name(pointer: dict, *keys) -> str | None:
    """De naam onder de eerste sleutel die er is: de nieuwe (`lineair`, `mlp`) en daarna de oude (`mg`, `correctie`)."""
    return next((pointer[k] for k in keys if pointer.get(k)), None)


def set_active_mg_weights(path) -> None:
    """Schrijf actief.json naast het gewichtenbestand: de bot laadt dat bestand voortaan standaard.
    Een eerder gekoppelde mlp of cnn wordt losgelaten: die hoort bij de vorige lineaire lijn."""
    path = Path(path)
    (path.parent / "actief.json").write_text(json.dumps({"lineair": path.name}), encoding="utf-8")


def load_mg_correction(path) -> None:
    """Laad een mg_mlp_v<n>.json (ticket 14; ook het oude mg_correctie_2a_v<n>.json); "geen" zet de correctie uit.

    De correctie is getraind op één lineaire lijn: wijkt die af van MG_WEIGHTS en MG_TEMPO, dan klopt de som niet meer.
    """
    global MG_CORRECTION, MG_CORRECTION_FILE
    if path == "geen":
        MG_CORRECTION, MG_CORRECTION_FILE = None, None
        return
    data = read_model(path)
    if data["model"] != "mlp":
        raise ValueError(f"{path}: geen mlp-correctie (model is '{data['model']}'); verwijs naar een mg_mlp_v<n>.json")
    _check_line(path, data)
    scale = data["scale"]  # de MLP rekent op kenmerk/scale: die deling zit hier al in de rijen
    layer1, layer2 = data["lagen"]
    rows = tuple(tuple(w / s for w, s in zip(row, scale)) for row in layer1["gewicht"])
    MG_CORRECTION = (rows, tuple(layer1["bias"]), tuple(layer2["gewicht"][0]))
    MG_CORRECTION_FILE = str(path)


def _check_line(path, data: dict) -> None:
    """Een mlp of cnn is getraind op één lineaire lijn: wijkt die af van MG_WEIGHTS en MG_TEMPO, dan klopt de som niet meer."""
    names = list(MG_WEIGHTS) + ["tempo"]
    if data["kenmerken"] != names:
        raise ValueError(f"{path}: de kenmerken komen niet overeen met MG_WEIGHTS plus 'tempo'")
    current = {**MG_WEIGHTS, "tempo": MG_TEMPO}
    off = {k: (v, current[k]) for k, v in data["gewichten"].items() if abs(v - current[k]) > 0.01}
    if off:
        raise ValueError(f"{path}: getraind op andere lineaire gewichten dan de bot nu gebruikt (verschil bij {sorted(off)}); "
                         "gebruik --mg-gewichten met het bestand waarmee het is getraind")


def load_mg_cnn(path) -> None:
    """Laad een mg_cnn_v<n>.json (ticket 13 fase 2b): de bot schat er de diepte van de wortelstelling mee. "geen" zet het uit.
    Vereist numpy."""
    global MG_CNN, MG_CNN_FILE
    if path == "geen":
        MG_CNN, MG_CNN_FILE = None, None
        return
    data = read_model(path)
    if data["model"] != "cnn":
        raise ValueError(f"{path}: geen cnn (model is '{data['model']}'); verwijs naar een mg_cnn_v<n>.json")
    if not data["meta"].get("diepte_mediaan"):
        raise ValueError(f"{path}: geen diepte_mediaan in meta: dit cnn is zonder diepte-labels getraind en kan de tijd niet sturen")
    if MG_CNN_EVAL:  # alleen de cp-correctie hoort bij een lineaire lijn; de diepteschatting niet (spec 10: alleen de tijd)
        _check_line(path, data)
    from fiveaichess.heuristics.netwerk import CnnNet  # numpy pas hier nodig
    MG_CNN, MG_CNN_FILE = CnnNet(data), str(path)


def set_active_mg_cnn(path) -> None:
    """Zet het cnn in actief.json naast de actieve gewichten (zelfde controle als bij de mlp); een bestaande mlp blijft."""
    path = Path(path)
    pointer = path.parent / "actief.json"
    pointer_data = _read_json(pointer) if pointer.is_file() else {}
    name = _pointer_name(pointer_data, "lineair", "mg")
    if not name:
        raise ValueError("zet eerst gewichten actief: het cnn hoort bij die lineaire lijn")
    weights, line = read_model(path.parent / name)["gewichten"], read_model(path)["gewichten"]
    if any(abs(line[k] - weights[k]) > 0.01 for k in weights):
        raise ValueError(f"{path.name} is getraind op andere lineaire gewichten dan {name} (de actieve)")
    pointer.write_text(json.dumps({"lineair": name, **({"mlp": m} if (m := _pointer_name(pointer_data, "mlp", "correctie")) else {}),
                                   "cnn": path.name}), encoding="utf-8")


def cnn_file_to_load(pointer=ACTIEF_POINTER) -> str | None:
    """Welk cnn geldt: omgevingsvariabele ("geen" = geen), dan actief.json; niet bij eigen gewichten (zie correction_file_to_load)."""
    env = os.getenv("FIVEAICHESS_MG_CNN")
    if env:
        return None if env == "geen" else env
    pointer = Path(pointer)
    if os.getenv("FIVEAICHESS_MG_WEIGHTS") or not pointer.is_file():
        return None
    name = _pointer_name(_read_json(pointer), "cnn")
    return str(pointer.parent / name) if name else None


def set_active_mg_correction(path) -> None:
    """Zet de correctie in actief.json naast de gewichten die er al actief zijn (die moeten bij de correctie passen)."""
    path = Path(path)
    pointer = path.parent / "actief.json"
    name = _pointer_name(_read_json(pointer), "lineair", "mg") if pointer.is_file() else None
    if not name:
        raise ValueError("zet eerst gewichten actief (--actief bij fase 1): de correctie hoort bij die lineaire lijn")
    weights = read_model(path.parent / name)["gewichten"]
    lineair = read_model(path)["gewichten"]
    if any(abs(lineair[k] - weights[k]) > 0.01 for k in weights):
        raise ValueError(f"{path.name} is getraind op andere lineaire gewichten dan {name} (de actieve)")
    pointer_data = _read_json(pointer)
    pointer.write_text(json.dumps({"lineair": name, "mlp": path.name, **({"cnn": pointer_data["cnn"]} if "cnn" in pointer_data else {})}),
                       encoding="utf-8")


def correction_file_to_load(pointer=ACTIEF_POINTER) -> str | None:
    """Welke correctie geldt: omgevingsvariabele ("geen" = geen), dan actief.json, dan geen.

    Wie met een eigen gewichtenbestand speelt (variabele of --mg-gewichten), krijgt de correctie van actief.json niet:
    die hoort bij de gewichten uit actief.json.
    """
    env = os.getenv("FIVEAICHESS_MG_CORRECTIE")
    if env:
        return None if env == "geen" else env
    pointer = Path(pointer)
    if os.getenv("FIVEAICHESS_MG_WEIGHTS") or not pointer.is_file():
        return None
    name = _pointer_name(_read_json(pointer), "mlp", "correctie")
    return str(pointer.parent / name) if name else None


def weights_file_to_load(pointer=ACTIEF_POINTER) -> str | None:
    """Welk gewichtenbestand geldt: omgevingsvariabele ("geen" = v0), dan actief.json, dan v0 (None)."""
    env = os.getenv("FIVEAICHESS_MG_WEIGHTS")
    if env:
        return None if env == "geen" else env
    pointer = Path(pointer)
    if not pointer.is_file():
        return None
    try:
        data = _read_json(pointer)
        name = _pointer_name(data, "lineair", "mg")
        if name:
            return str(pointer.parent / name)
        if data.get("nnue"):  # spec 10: de gewichten komen dan uit het nnue-bestand
            return None
        raise ValueError("geen lineair en geen nnue")
    except (AttributeError, TypeError, ValueError) as e:
        raise ValueError(f'{pointer}: verwacht {{"lineair": "mg_lineair_v<n>.json"}}') from e


# zonder bestand gelden de beginwaarden hierboven (v0); de variabele zorgt dat ook workers van play_match het bestand laden
MG_WEIGHTS_FILE = weights_file_to_load()
if MG_WEIGHTS_FILE:
    load_mg_weights(MG_WEIGHTS_FILE)
# een mlp of cnn die niet bij de lineaire lijn past, mag de bot niet laten crashen (En Croissant ziet dan "disconnected"):
# waarschuwen en zonder spelen; play_match kan het daarna nog met --mg-gewichten, --mg-correctie of --mg-cnn rechtzetten
if correction_file_to_load():
    try:
        load_mg_correction(correction_file_to_load())
    except ValueError as e:
        print(f"waarschuwing: mlp-correctie niet geladen: {e}", file=sys.stderr)
if cnn_file_to_load():
    try:
        load_mg_cnn(cnn_file_to_load())
    except ImportError:  # geen numpy: de bot speelt gewoon zonder cnn (zonder diepteschatting)
        print("waarschuwing: numpy ontbreekt, het cnn wordt niet gebruikt (pip install numpy)", file=sys.stderr)
    except ValueError as e:
        print(f"waarschuwing: cnn niet geladen: {e}", file=sys.stderr)


# --- eindspel-evaluatie (ticket 11, spec end_game/01 en 02): beginwaarden in centipion
EG_PHASE_WEIGHTS = {chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4}  # startwaarde 24
EG_BLEND_FROM = 0.45  # boven deze fasewaarde telt alleen het middenspel
EG_BLEND_TO = 0.25  # onder deze fasewaarde telt alleen het eindspel; ertussen lineair ingeblend
TIME_FACTOR_MG = 1.25  # vermenigvuldiger op het zetbudget bij klok, middenspel (was 1,5 met vast 30 zetten te gaan; 1,0 was te krap: diepte 4 i.p.v. 5)
TIME_GAME_MOVES = 50  # verwachte partijlengte (zetten) voor de resterende zetten als de klok geen movestogo geeft
TIME_MIN_MOVES_TO_GO = 20  # ondergrens op de resterende zetten
TIME_MAX_SHARE = 0.10  # plafond per zet: deel van de resterende klok (alleen met geschatte zetten, niet met movestogo)
TIME_FACTOR_EG = 1.0  # idem, eindspel; ertussen lineair (0,8 x MG, zoals voorheen)
# dynamisch tijdsbeheer (spec_tijdsbeheer_dynamisch): beginwaarden, nog te kalibreren met play_match --klok
TIME_DYNAMIC = os.getenv("FIVEAICHESS_TIME_DYNAMIC", "1") == "1"  # standaard aan; 0 = tijdsbeheer van vóór deze spec
TIME_SOFT_FACTORS = (0.6, 0.8, 1.3)  # zachte limiet: beste zet >= 4 diepten gelijk, = 3 diepten, veranderd in de laatste 2
TIME_DROP_FACTORS = (0.30, 1.3, 1.5)  # scoreval (pionnen) boven de drempel: factor; boven 2x de drempel: maximale factor
TIME_HARD_FACTOR = 3.0  # harde limiet = dit maal de zachte, nooit meer dan 0,9 * resterende tijd - marge
TIME_LOW_THRESHOLD = 2.0  # s: onder deze resterende tijd geen dynamisch beheer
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
EG_MOPUP_EDGE = 10  # per stap dat de verliezende koning verder van het midden staat
EG_MOPUP_KINGS = 10  # per stap dat de koningen dichter bij elkaar staan (spec: 4; met 4 won de bot K+T niet betrouwbaar op diepte 3)
EG_MOPUP_WITH_PAWNS = os.getenv("FIVEAICHESS_MOPUP_PIONNEN", "1") == "1"  # spec 21: mop-up ook als de verdediger nog pionnen heeft (winnaar: dame of 2 torens)
EG_OPPOSITE_BISHOPS = 0.3  # schaal bij lopers van ongelijke kleur (0,5 bij twee of meer pionnen verschil)
EG_OPPOSITE_BISHOPS_2PAWNS = 0.5
EG_QUEEN_VS_PAWN = 0.2  # dame tegen pion op de 7e rij (a, c, f, h) met de verdedigende koning ernaast
EG_REPETITION_WINNING = 30  # straf voor de kant die wint bij een herhaalde stelling
EG_REPETITION_LOSING = 20  # bonus voor de kant die verliest
EG_MOBILITY_FACTOR = 0.5  # spec 11: gewicht van de eindspelmobiliteit (alleen met de volledige kenmerkset)


# --- spec 10: evaluatiemodel heuristiek + NNUE (nnue_v<n>.json). Staat het in actief.json (sleutel "nnue") of in
# FIVEAICHESS_NNUE, dan komen de lineaire gewichten (mg en eg) uit dat bestand en telt de NNUE in elk blad mee.
MG_NNUE = None        # NnueNet, of None (alleen de heuristiek)
MG_NNUE_FILE = None
EG_WEIGHTS = None     # gewicht per eindspelkenmerk uit het nnue-bestand, of None (de EG_*-waarden hierboven)
NNUE_SET = None       # "goedkoop" (spec 10) of "volledig" (spec 11): welke kenmerken het geladen nnue-bestand gebruikt
NNUE_MG_NAMES = MG_CHEAP_KEYS + ("tempo",)
NNUE_EG_NAMES = ("material", "king_centre", "doubled", "isolated", "backward", "rook_seventh", "passed",
                 "king_near_passed", "rook_behind", "tempo")
NNUE_SETS = {"goedkoop": (NNUE_MG_NAMES, NNUE_EG_NAMES),
             "volledig": (MG_FULL_KEYS + ("tempo",), NNUE_EG_NAMES[:-1] + ("mobility", "tempo"))}


def load_nnue(path) -> None:
    """Laad nnue_v<n>.json: de NNUE en de bevroren lineaire gewichten. Vereist numpy."""
    global MG_NNUE, MG_NNUE_FILE, MG_WEIGHTS, MG_TEMPO, EG_WEIGHTS, EG_TEMPO, NNUE_SET
    data = read_model(path)
    if data["model"] != "nnue":
        raise ValueError(f"{path}: geen nnue (model is '{data['model']}'); verwijs naar een nnue_v<n>.json")
    names = (tuple(data["kenmerken_mg"]), tuple(data["kenmerken_eg"]))
    kind = next((k for k, v in NNUE_SETS.items() if v == names), None)
    if kind is None:
        raise ValueError(f"{path}: de kenmerken komen niet overeen met een kenmerkset ({', '.join(NNUE_SETS)})")
    from fiveaichess.heuristics.nnue import NnueNet
    net = NnueNet(data)  # eerst het net: faalt numpy, dan blijven de gewichten zoals ze waren
    mg, eg = data["gewichten_mg"], data["gewichten_eg"]
    MG_WEIGHTS = MappingProxyType({**MG_WEIGHTS, **{k: mg[k] for k in names[0][:-1]}})  # goedkoop: de 8 dure ongebruikt
    MG_TEMPO, EG_TEMPO = mg["tempo"], eg["tempo"]
    EG_WEIGHTS = MappingProxyType({k: eg[k] for k in names[1][:-1]})
    MG_NNUE, MG_NNUE_FILE, NNUE_SET = net, str(path), kind


def nnue_file_to_load(pointer=ACTIEF_POINTER) -> str | None:
    """Welke NNUE geldt: FIVEAICHESS_NNUE ("geen" = geen), dan actief.json; niet bij eigen middenspelgewichten."""
    env = os.getenv("FIVEAICHESS_NNUE")
    if env:
        return None if env == "geen" else env
    pointer = Path(pointer)
    if os.getenv("FIVEAICHESS_MG_WEIGHTS") or not pointer.is_file():
        return None
    name = _pointer_name(_read_json(pointer), "nnue")
    return str(pointer.parent / name) if name else None


if nnue_file_to_load():
    try:
        load_nnue(nnue_file_to_load())
    except ImportError:  # zoals bij het cnn: zonder numpy speelt de bot met de heuristiek alleen (koppen = 0)
        print("waarschuwing: numpy ontbreekt, de NNUE wordt niet gebruikt (pip install numpy)", file=sys.stderr)
    except (OSError, ValueError) as e:
        print(f"waarschuwing: NNUE niet geladen, de bot speelt met de heuristiek alleen: {e}", file=sys.stderr)
