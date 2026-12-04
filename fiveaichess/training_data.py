"""Middenspel-data klaarmaken voor het netwerk (ticket 12b): filteren, groeperen per pseudo-partij, splitsen.

Invoer: de CSV's van ticket 12 (`middenspel_train.csv`, `middenspel_test.csv`). Uitvoer: één CSV met de kolommen
`tempo`, `groep` en `deel` erbij. Het groeperen heeft numpy nodig (pip install numpy).
"""
import csv
import random
from collections import Counter
from pathlib import Path

import chess

from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics.opening import _castled, _developed

W, B = chess.WHITE, chess.BLACK
VALUES = {**cfg.MG_VALUES, chess.KING: 10_000}
SHARES = (("train", 0.8), ("val", 0.1), ("test", 0.1))
EXTRA = ("tempo", "groep", "deel")


def _opening_not_done(board: chess.Board) -> bool:
    """Zelfde voorwaarde als trigger E in `opening._setup_done`, zonder de torenverbinding."""
    ready = all(_castled(board, c) or not board.has_castling_rights(c) for c in (W, B))
    return not (ready and _developed(board, W) + _developed(board, B) >= cfg.MIN_DEVELOPED)


def _winning_capture(board: chess.Board) -> bool:
    """De speler aan zet kan een duurder of ongedekt stuk slaan. Benadering van 'SEE > 0', zoals `opening._tension`."""
    for move in board.generate_legal_captures():
        victim = board.piece_type_at(move.to_square)
        if victim is None:  # en passant: pion slaat pion, gelijke ruil
            continue
        if VALUES[victim] > VALUES[board.piece_type_at(move.from_square)] \
                or not board.is_attacked_by(not board.turn, move.to_square):
            return True
    return False


def reject_reason(row: dict) -> str | None:
    """Waarom een rij niet bruikbaar is voor het middenspelnetwerk, of None als ze blijft."""
    phase = float(row["fase"])
    if phase < cfg.EG_BLEND_FROM:  # daaronder mengt evaluate_game het eindspel in
        return "blendzone"
    board = chess.Board(row["fen"])
    if phase >= 1.0 and _opening_not_done(board):
        return "opening"
    if board.is_check() or _winning_capture(board):  # de zoeker evalueert alleen rustige bladeren
        return "niet_rustig"
    return None


def _bits(fens: list[str]):
    import numpy as np
    x = np.zeros((len(fens), 768), dtype=np.float32)
    for i, fen in enumerate(fens):
        for sq, piece in chess.Board(fen).piece_map().items():
            x[i, (piece.piece_type - 1 + 6 * (piece.color == B)) * 64 + sq] = 1
    return x


def _diff_rows(x, start: int, stop: int):
    """Aantal velden waarin de stellingen start..stop verschillen van alle stellingen (12 x 64 bits)."""
    count = x.sum(axis=1)
    return count[start:stop, None] + count[None, :] - 2 * (x[start:stop] @ x.T)


def group_positions(fens: list[str], max_diff: int = 4, block: int = 500) -> list[int]:
    """Pseudo-partijen: stellingen die hooguit `max_diff` velden verschillen komen in dezelfde groep (union-find).
    shortcut: kwadratisch in het aantal stellingen (~1 min voor 30 000); bij veel meer data een index per pionstructuur."""
    import numpy as np
    x = _bits(fens)
    parent = list(range(len(fens)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for start in range(0, len(fens), block):
        for i, j in zip(*np.nonzero(_diff_rows(x, start, start + block) <= max_diff)):
            a, b = find(start + int(i)), find(int(j))
            if a != b:
                parent[a] = b
    return [find(i) for i in range(len(fens))]


def split_groups(groups: list[int], seed: int = 1) -> list[str]:
    """Hele groepen in willekeurige volgorde naar train, val, test tot elk deel zijn aandeel rijen heeft (80/10/10)."""
    size = Counter(groups)
    order = sorted(size)
    random.Random(seed).shuffle(order)
    part_of, filled, total = {}, 0, len(groups)
    for g in order:
        bound = 0.0
        for name, share in SHARES:
            bound += share
            if filled < bound * total:
                part_of[g] = name
                break
        filled += size[g]
    return [part_of[g] for g in groups]


def near_share(fens: list[str], parts: list[str], max_diff: int = 2) -> float:
    """Aandeel teststellingen met een trainstelling binnen `max_diff` velden (de lekcontrole)."""
    x = _bits(fens)
    test = [i for i, p in enumerate(parts) if p == "test"]
    train = [i for i, p in enumerate(parts) if p == "train"]
    if not test or not train:
        return 0.0
    near = 0
    for start in range(0, len(test), 500):
        rows = x[test[start:start + 500]]
        diff = rows.sum(1)[:, None] + x[train].sum(1)[None, :] - 2 * (rows @ x[train].T)
        near += int((diff.min(axis=1) <= max_diff).sum())
    return near / len(test)


def prepare(in_dir: str | Path, out_path: str | Path, max_diff: int = 4, seed: int = 1) -> dict:
    """Lees de middenspel-CSV's van ticket 12, filter, groepeer, splits en schrijf één CSV. Geeft tellingen terug."""
    rows, fieldnames, stats = [], None, Counter()
    for name in ("middenspel_train.csv", "middenspel_test.csv"):
        path = Path(in_dir) / name
        if not path.exists():  # bij weinig rijen schrijft ticket 12 soms geen testbestand
            continue
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = fieldnames or reader.fieldnames
            for row in reader:
                stats["gelezen"] += 1
                reason = reject_reason(row)
                if reason:
                    stats[reason] += 1
                else:
                    rows.append(row)
    if not rows:
        raise ValueError("geen bruikbare rijen over na het filteren")
    fens = [r["fen"] for r in rows]
    groups = group_positions(fens, max_diff)
    parts = split_groups(groups, seed)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames) + list(EXTRA))
        writer.writeheader()
        for row, g, p in zip(rows, groups, parts):
            writer.writerow({**row, "tempo": 1 if row["aan_zet"] == "w" else -1, "groep": g, "deel": p})
    size = Counter(groups)
    return {"tellingen": dict(stats), "over": len(rows), "per_deel": dict(Counter(parts)),
            "groepen": len(size), "grootste_groep": max(size.values()),
            "lek_test_binnen_2": near_share(fens, parts, 2)}
