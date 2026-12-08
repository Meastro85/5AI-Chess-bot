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


def _close_pairs(x, max_diff: int, label: str | None = None):
    """Alle paren (i, j) die op hooguit `max_diff` bits verschillen, per pakket als twee arrays (dubbels mogelijk).

    Exact via het duivenhokprincipe: de 64 velden zitten in `max_diff + 2` banden. Twee borden die op hooguit
    `max_diff` velden verschillen, zijn in minstens twee banden helemaal gelijk. Per paar banden komen borden met
    dezelfde stukken op die velden in één emmer, en alleen binnen een emmer wordt vergeleken. Een botsing van de
    hash voegt alleen kandidaten toe, die de echte vergelijking daarna weer weggooit.
    """
    import itertools
    import time
    import numpy as np
    n, t0, small = len(x), time.time(), 64
    planes = x.reshape(n, 12, 64)
    piece = ((planes.argmax(1) + 1) * planes.max(1)).astype(np.uint8)  # (n, 64): 0 = leeg, 1..12 = stuk
    count = x.sum(1)
    mult = np.random.default_rng(0).integers(1, 2**63, 64, dtype=np.uint64) | np.uint64(1)
    bands = max_diff + 2
    pairs = list(itertools.combinations(range(bands), 2))

    def close(a, b):  # bits verschil tussen de borden a[k] en b[k], zonder de 768 bits op te vragen
        pa, pb = piece[a], piece[b]
        return ((pa != pb) * (1 + ((pa != 0) & (pb != 0)))).sum(1) <= max_diff

    for k, (b1, b2) in enumerate(pairs):
        cols = np.r_[b1:64:bands, b2:64:bands]
        with np.errstate(over="ignore"):
            key = (piece[:, cols].astype(np.uint64) * mult[cols]).sum(1)
        order = np.argsort(key, kind="stable")
        ks = key[order]
        starts = np.r_[0, np.flatnonzero(np.diff(ks)) + 1, n]
        size = np.repeat(np.diff(starts), np.diff(starts))  # emmergrootte per gesorteerde plaats
        pos = np.arange(n)
        for d in range(1, small):  # kleine emmers: alle paren op afstand d in de gesorteerde volgorde
            m = (pos + d < n) & (size <= small)
            m[m] &= ks[pos[m] + d] == ks[pos[m]]
            if not m.any():
                break
            for c in range(0, int(m.sum()), 1_000_000):
                a, b = order[pos[m][c:c + 1_000_000]], order[pos[m][c:c + 1_000_000] + d]
                keep = close(a, b)
                yield a[keep], b[keep]
        for lo, hi in zip(starts[:-1], starts[1:]):  # grote emmers: in blokken met een matrixproduct
            if hi - lo <= small:
                continue
            idx = order[lo:hi]
            for s in range(0, len(idx), 500):
                rows = idx[s:s + 500]
                i, j = np.nonzero(count[rows, None] + count[None, idx] - 2 * (x[rows] @ x[idx].T) <= max_diff)
                yield rows[i], idx[j]
        if label:
            print(f"{label}: stap {k + 1}/{len(pairs)} klaar na {time.time() - t0:.0f} s", flush=True)


def group_positions(fens: list[str], max_diff: int = 4, label: str | None = None) -> list[int]:
    """Pseudo-partijen: stellingen die hooguit `max_diff` velden verschillen komen in dezelfde groep (union-find)."""
    x = _bits(fens)
    parent = list(range(len(fens)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a_arr, b_arr in _close_pairs(x, max_diff, label):
        for i, j in zip(a_arr.tolist(), b_arr.tolist()):
            a, b = find(i), find(j)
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


def near_share(fens: list[str], parts: list[str], max_diff: int = 2, label: str | None = None) -> float:
    """Aandeel teststellingen met een trainstelling binnen `max_diff` velden (de lekcontrole)."""
    n_test = parts.count("test")
    if not n_test or "train" not in parts:
        return 0.0
    near = set()
    for a_arr, b_arr in _close_pairs(_bits(fens), max_diff, label):
        for i, j in zip(a_arr.tolist(), b_arr.tolist()):
            if {parts[i], parts[j]} == {"test", "train"}:
                near.add(i if parts[i] == "test" else j)
    return len(near) / n_test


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
                if stats["gelezen"] % 100_000 == 0:
                    print(f"inlezen: {stats['gelezen']} rijen, {len(rows)} over", flush=True)
                reason = reject_reason(row)
                if reason:
                    stats[reason] += 1
                else:
                    rows.append(row)
    if not rows:
        raise ValueError("geen bruikbare rijen over na het filteren")
    print(f"ingelezen: {stats['gelezen']} rijen, {len(rows)} over na het filteren", flush=True)
    fens = [r["fen"] for r in rows]
    groups = group_positions(fens, max_diff, "groeperen")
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
            "lek_test_binnen_2": near_share(fens, parts, 2, "lekcontrole")}
