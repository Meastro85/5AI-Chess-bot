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
CASTLE_BEFORE_PLY = 14  # doel 5: rokade vóór ply 14

# --- keuze van de zet
WHITE_PROFILES = ("english", "italian")  # als wit kiest de bot bij zet 1 willekeurig een profiel
BLACK_VS_E4 = ("italian", "caro", "french", "sicilian")  # als zwart tegen 1.e4: ...e5, ...c6, ...e6 of ...c5
EQUAL_TOLERANCE = 0.25  # zetten binnen deze marge van de beste score zijn gelijk (willekeur)
SAFETY_MARGIN = float(os.getenv("FIVEAICHESS_SAFETY_MARGIN", "0.5"))  # veiligheid: max. verlies (pionnen) t.o.v. de beste zet na 2 plies; spec 10: te kalibreren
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
ACTIEF_POINTER = Path(__file__).resolve().parents[2] / "data" / "gewichten" / "actief.json"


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
EG_MOPUP_EDGE = 10  # per stap dat de verliezende koning verder van het midden staat
EG_MOPUP_KINGS = 10  # per stap dat de koningen dichter bij elkaar staan (spec: 4; met 4 won de bot K+T niet betrouwbaar op diepte 3)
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
