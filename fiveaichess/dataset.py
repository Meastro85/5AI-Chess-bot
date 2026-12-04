"""Trainingsdata voor het middenspel- en eindspelnetwerk uit de Lichess-evaluaties (ticket 12).

Een rij uit de bron heeft `fen`, `cp`, `mate`, `depth`. Hier worden rijen per stelling samengevoegd (diepste evaluatie),
gefilterd, naar de fase gerekend en omgezet naar kenmerken (x) en een label (y = cp vanuit wit). Alleen python-chess nodig.
"""
import csv
import hashlib
import itertools
from pathlib import Path
from typing import Iterable, Iterator

import chess

from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics.endgame import EG_KEYS, _scale, endgame_features, insufficient_material, phase_value
from fiveaichess.heuristics.middlegame import NON_PAWN, features as mg_features

W, B = chess.WHITE, chess.BLACK
KINDS = ("middenspel", "eindspel")
MG_COLUMNS = tuple(cfg.MG_WEIGHTS)
EG_COLUMNS = EG_KEYS + ("mopup",)
COLUMNS = {"middenspel": MG_COLUMNS, "eindspel": EG_COLUMNS}
META = ("fen", "aan_zet", "diepte", "fase", "schaal", "cp_wit")
PIECE_POINTS = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def best_per_position(rows: Iterable[dict]) -> Iterator[dict]:
    """Eén rij per stelling: de diepste. Rijen van dezelfde stelling moeten achter elkaar staan; een stelling die
    later nog eens opduikt wordt overgeslagen. shortcut: staan de rijen niet gegroepeerd, dan is de eerste groep niet
    altijd de diepste; kijk bij de eerste echte run naar de diepteverdeling in de uitvoer."""
    seen: set[str] = set()
    for fen, group in itertools.groupby(rows, key=lambda r: _key(r["fen"])):
        best = max(group, key=lambda r: r["depth"] or 0)
        if fen not in seen:
            seen.add(fen)
            yield best


def _key(fen: str) -> str:
    return " ".join(fen.split()[:4])  # de zetnummers horen niet bij de stelling


def split_of(fen: str, test_share: float = 0.1) -> str:
    """Dezelfde stelling komt altijd in hetzelfde deel (hash van de FEN zonder zetnummers)."""
    h = int(hashlib.md5(_key(fen).encode()).hexdigest(), 16) % 1000
    return "test" if h < test_share * 1000 else "train"


def _material(board: chess.Board) -> int:
    return sum(p * (len(board.pieces(pt, W)) - len(board.pieces(pt, B))) for pt, p in PIECE_POINTS.items())


def check_sign(rows: Iterable[dict], limit: int = 20000) -> dict:
    """Is `cp` vanuit wit of vanuit de speler aan zet? Vergelijk de correlatie met het materiaalverschil."""
    xs, ys_white, ys_mover = [], [], []
    for row in itertools.islice(rows, limit):
        if row["cp"] is None:
            continue
        board = chess.Board(row["fen"])
        diff = _material(board)
        xs.append(row["cp"])
        ys_white.append(diff)
        ys_mover.append(diff if board.turn == W else -diff)
    c_white, c_mover = _corr(xs, ys_white), _corr(xs, ys_mover)
    return {"rijen": len(xs), "corr_wit": c_white, "corr_aan_zet": c_mover,
            "cp_van": "wit" if c_white > c_mover else "aan-zet"}


def _corr(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n < 2:
        return 0.0
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va, vb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
    return cov / (va * vb) ** 0.5 if va and vb else 0.0


def _mg_vector(board: chess.Board) -> dict[str, float]:
    """Kenmerken wit min zwart, met de koningsveiligheid geschaald zoals in `evaluate_middlegame`."""
    non_pawn = sum(cfg.MG_VALUES[pt] * len(board.pieces(pt, c)) for pt in NON_PAWN for c in (W, B))
    scale = min(1.0, non_pawn / cfg.MG_KING_SAFETY_FULL_AT)
    white, black = mg_features(board, W), mg_features(board, B)
    return {k: (white[k] - black[k]) * (scale if k in cfg.MG_KING_KEYS else 1.0) for k in MG_COLUMNS}


def _eg_vector(board: chess.Board) -> dict[str, float]:
    white, black = endgame_features(board, W), endgame_features(board, B)
    return {k: white[k] - black[k] for k in EG_COLUMNS}


def make_records(rows: Iterable[dict], cp_van: str, min_depth: int = 20, boundary: float = 0.35,
                 clip: int = 1000, stats: dict | None = None) -> Iterator[tuple[str, dict]]:
    """Geef (soort, record) per bruikbare stelling. `stats` telt wat er is weggelaten en waarom."""
    stats = stats if stats is not None else {}
    count = lambda why: stats.__setitem__(why, stats.get(why, 0) + 1)
    for row in best_per_position(rows):
        depth = row["depth"] or 0
        if row["cp"] is None or row["mate"] is not None:
            count("mat"); continue
        if depth < min_depth:
            count("te_ondiep"); continue
        try:
            board = chess.Board(row["fen"])
        except ValueError:
            count("ongeldige_fen"); continue
        if not board.is_valid() or board.is_game_over() or insufficient_material(board):
            count("onbruikbare_stelling"); continue
        phase = phase_value(board)
        kind = "middenspel" if phase >= boundary else "eindspel"
        cp = row["cp"] if cp_van == "wit" or board.turn == W else -row["cp"]
        record = {"fen": row["fen"], "aan_zet": "w" if board.turn == W else "b", "diepte": depth,
                  "fase": round(phase, 4), "schaal": _scale(board) if kind == "eindspel" else 1.0,
                  "cp_wit": max(-clip, min(clip, cp))}
        record.update(_mg_vector(board) if kind == "middenspel" else _eg_vector(board))
        yield kind, record


def write_dataset(records: Iterable[tuple[str, dict]], out_dir: str | Path, per_kind: int,
                  test_share: float = 0.1) -> dict:
    """Schrijf `<soort>_train.csv` en `<soort>_test.csv`; stop als beide soorten `per_kind` rijen hebben."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files, writers, counts = {}, {}, {k: 0 for k in KINDS}
    sums = {k: [0, 0.0, 0] for k in KINDS}  # aantal, som cp, aantal met |cp| >= 300
    try:
        for kind, rec in records:
            if counts[kind] >= per_kind:
                continue
            split = split_of(rec["fen"], test_share)
            if (kind, split) not in writers:
                files[kind, split] = open(out / f"{kind}_{split}.csv", "w", newline="", encoding="utf-8")
                writers[kind, split] = csv.DictWriter(files[kind, split], fieldnames=META + COLUMNS[kind])
                writers[kind, split].writeheader()
            writers[kind, split].writerow(rec)
            counts[kind] += 1
            sums[kind][0] += 1
            sums[kind][1] += rec["cp_wit"]
            sums[kind][2] += abs(rec["cp_wit"]) >= 300
            if all(c >= per_kind for c in counts.values()):
                break
    finally:
        for f in files.values():
            f.close()
    return {k: {"rijen": n, "gem_cp": (s / n if n else 0.0), "aandeel_groot": (big / n if n else 0.0)}
            for k, (n, s, big) in sums.items()}
