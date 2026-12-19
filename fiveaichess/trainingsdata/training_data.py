"""Middenspel-data klaarmaken voor het netwerk (ticket 12b): filteren, groeperen per pseudo-partij, splitsen.

Invoer: de CSV's van ticket 12 (`middenspel_train.csv`, `middenspel_test.csv`). Uitvoer: één CSV met de kolommen
`tempo`, `groep` en `deel` erbij. Het groeperen heeft numpy nodig (pip install numpy).
"""
import csv
import math
import multiprocessing
import tempfile
import random
from collections import Counter
from pathlib import Path

import chess

from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics.endgame import _mopup, _scale, _terms, blend, insufficient_material
from fiveaichess.heuristics.middlegame import cheap_features, features, king_scale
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
    x = np.zeros((len(fens), 768), dtype=np.uint8)  # 1 byte per bit: 2,8M stellingen = 2,1 GB (float32: 8,5 GB)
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
    count = x.sum(1, dtype=np.int64)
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
                common = x[rows].astype(np.float32) @ x[idx].T.astype(np.float32)  # float voor BLAS
                i, j = np.nonzero(count[rows, None] + count[None, idx] - 2 * common <= max_diff)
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

# --------------------------------------------------------------------------- spec 10: data voor de NNUE
def nnue_columns(kenmerken: str = "goedkoop") -> tuple[tuple, tuple, tuple]:
    """(mg-kolommen, eg-kolommen, alle kolommen) voor een kenmerkset uit cfg.NNUE_SETS (spec 11)."""
    mg_names, eg_names = cfg.NNUE_SETS[kenmerken]
    mg, eg = tuple(f"mg_{k}" for k in mg_names), tuple(f"eg_{k}" for k in eg_names)
    return mg, eg, ("fen", "cp_zet", "p", "koningsschaal", "schaal", "mopup", "onvoldoende") + mg + eg + ("groep", "deel")


NNUE_MG, NNUE_EG, NNUE_COLUMNS = nnue_columns("goedkoop")
NNUE_FILES = ("middenspel_train.csv", "middenspel_test.csv", "eindspel_train.csv", "eindspel_test.csv")
NNUE_MIN_EG_SHARE = 0.3
NNUE_MAX_GROUP = 0.01  # aandeel rijen waarboven een groep per stelling gesplitst wordt


def nnue_reject_reason(board: chess.Board) -> str | None:
    if board.is_check() or _winning_capture(board):  # zoals reject_reason: de zoeker evalueert alleen rustige bladeren
        return "niet_rustig"
    if any(chess.popcount(board.occupied_co[c]) == 1 for c in (W, B)):
        return "kale_koning"
    return None


def nnue_record(board: chess.Board, cp_wit: float, kenmerken: str = "goedkoop") -> dict:
    """Eén rij van nnue_klaar.csv zonder groep en deel. Kenmerken als mijn - zijn vanuit de speler aan zet,
    met dezelfde functies als de bot (cheap_features of features, _terms), zodat training en spel niet uit elkaar lopen."""
    me, opp = board.turn, not board.turn
    full = kenmerken == "volledig"
    mg_f = features if full else cheap_features
    mine, theirs = mg_f(board, me), mg_f(board, opp)
    eg_mine, eg_theirs = _terms(board, me, full), _terms(board, opp, full)
    mg_names, eg_names = (names[:-1] for names in cfg.NNUE_SETS[kenmerken])
    rec = {"fen": board.fen(), "cp_zet": cp_wit if me == W else -cp_wit, "p": blend(board),
           "koningsschaal": king_scale(board), "schaal": _scale(board), "mopup": _mopup(board, me) - _mopup(board, opp),
           "onvoldoende": int(insufficient_material(board))}
    rec.update({f"mg_{k}": mine[k] - theirs[k] for k in mg_names})
    rec.update({f"eg_{k}": eg_mine[k] - eg_theirs[k] for k in eg_names})
    rec["mg_tempo"] = rec["eg_tempo"] = 1
    return rec


def _remove(path: Path) -> None:
    """Het tussenbestand opruimen; een vergrendeld bestand (virusscanner, OneDrive) mag het resultaat niet laten mislukken."""
    try:
        path.unlink()
    except PermissionError:
        print(f"waarschuwing: tussenbestand {path} is in gebruik, verwijder het later zelf", flush=True)


def _record_row(item: tuple[str, float, str]) -> tuple[str | None, dict | None]:
    """Werk voor één rij (moduleniveau, zodat multiprocessing op Windows ze kan oproepen): (reden, None) of (None, rij)."""
    fen, cp_wit, kenmerken = item
    board = chess.Board(fen)
    reason = nnue_reject_reason(board)
    return (reason, None) if reason else (None, nnue_record(board, cp_wit, kenmerken))


def _source_rows(in_dir, kenmerken: str):
    for name in NNUE_FILES:
        path = Path(in_dir) / name
        if path.exists():
            with open(path, newline="", encoding="utf-8") as src:
                for row in csv.DictReader(src):
                    yield row["fen"], float(row["cp_wit"]), kenmerken


def prepare_nnue(in_dir: str | Path, out_path: str | Path, max_diff: int = 4, seed: int = 1,
                 kenmerken: str = "goedkoop", workers: int = 1) -> dict:
    """Voeg de vier CSV's van ticket 12 samen, reken de kenmerken opnieuw uit de FEN, filter, groepeer, splits 80/10/10
    per groep en herhaal eindspelrijen (p > 0,5) in train tot NNUE_MIN_EG_SHARE. Twee keer lezen van een tussenbestand,
    zodat alleen de FEN's in het geheugen staan."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.gettempdir()) / (out.stem + "_tmp.csv")  # buiten OneDrive: die vergrendelt het bestand bij het synchroniseren
    columns = nnue_columns(kenmerken)[2]
    stats, fens, endgame = Counter(), [], []
    pool = multiprocessing.get_context("spawn").Pool(workers) if workers > 1 else None  # spawn: zoals op Windows, geen fork-deadlocks
    try:
        results = pool.imap(_record_row, _source_rows(in_dir, kenmerken), chunksize=2000) if pool \
            else map(_record_row, _source_rows(in_dir, kenmerken))  # imap houdt de volgorde, dus de split blijft gelijk
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns[:-2])
            writer.writeheader()
            for reason, rec in results:
                stats["gelezen"] += 1
                if stats["gelezen"] % 100_000 == 0:
                    print(f"inlezen: {stats['gelezen']} rijen, {len(fens)} over", flush=True)
                if reason:
                    stats[reason] += 1
                    continue
                writer.writerow(rec)
                fens.append(rec["fen"])
                endgame.append(rec["p"] > 0.5)
    finally:
        if pool:
            pool.terminate()
    if not fens:
        _remove(tmp)
        raise ValueError("geen bruikbare rijen over na het filteren")
    print(f"ingelezen: {stats['gelezen']} rijen, {len(fens)} over na het filteren", flush=True)
    groups = group_positions(fens, max_diff, "groeperen")
    size = Counter(groups)
    cap = NNUE_MAX_GROUP * len(fens)
    broken = sum(c for c in size.values() if c > cap)
    # shortcut: zonder openingsfilter ketent de opening (en kleine eindspelen) tot één reuzengroep; die wordt per
    # stelling gesplitst, dus daar kan val een buur in train hebben. Beter: een echte partij-id in de brondata.
    own: dict[str, int] = {}
    groups = [own.setdefault(fen, -(len(own) + 1)) if size[g] > cap else g for fen, g in zip(fens, groups)]
    parts = split_groups(groups, seed)
    missing = {name for name, _ in SHARES} - set(parts)
    if missing:
        _remove(tmp)
        raise ValueError(f"deel {sorted(missing)} is leeg: te weinig groepen om 80/10/10 te splitsen")
    n_train = parts.count("train")
    eg_train = sum(e for e, p in zip(endgame, parts) if p == "train")
    extra = max(0, math.ceil((NNUE_MIN_EG_SHARE * n_train - eg_train) / (1 - NNUE_MIN_EG_SHARE)))
    if extra and not eg_train:
        print("waarschuwing: geen eindspelrijen in train om te herhalen", flush=True)
        extra = 0
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        with open(tmp, newline="", encoding="utf-8") as src:
            for row, g, p in zip(csv.DictReader(src), groups, parts):
                writer.writerow({**row, "groep": g, "deel": p})
        added = 0
        while added < extra:  # val en test blijven onaangeroerd
            with open(tmp, newline="", encoding="utf-8") as src:
                for row, g, p, e in zip(csv.DictReader(src), groups, parts, endgame):
                    if p == "train" and e and added < extra:
                        writer.writerow({**row, "groep": g, "deel": p})
                        added += 1
    _remove(tmp)
    size = Counter(groups)
    return {"tellingen": dict(stats), "over": len(fens), "per_deel": dict(Counter(parts)), "groepen": len(size),
            "opgesplitst": broken,
            "grootste_groep": max(size.values()), "eindspel_herhaald": extra,
            "eindspel_aandeel_train": (eg_train + extra) / (n_train + extra) if n_train else 0.0}
