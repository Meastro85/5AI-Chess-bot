"""Datapipeline voor de volledige Lichess-dataset (spec_datapipeline_300m): shards op Parquet, hervatbaar, met een
memmap-export voor het trainen.

    stap 1  schoon_maken      bron -> <root>/schoon/bucket=NN/*.parquet            (DuckDB, geen Python per rij)
    stap 2  kenmerken_maken   schoon -> <root>/kenmerken/<set>/bucket=NN/*.parquet (kenmerken, indices, deel)
    stap 3  controle          lekcontrole van de split (kinderen op 1 ply)
    stap 4  exporteer         kenmerken -> <root>/training/<set>/<versie>/{train,val,test}/*.npy
    en      csv_omzetten      een oude nnue_klaar*.csv naar het schema van stap 2
"""
import datetime
import hashlib
import json
import multiprocessing
import os
import random
import struct
from collections import Counter
from pathlib import Path

import chess
import chess.polyglot
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from fiveaichess.trainingsdata.data_io import lees_tabel
from fiveaichess.heuristics import config as cfg
from fiveaichess.heuristics.endgame import insufficient_material, phase_value
from fiveaichess.heuristics.nnue import PAD, indices
from fiveaichess.trainingsdata.training_data import (NNUE_MIN_EG_SHARE, _opening_not_done, nnue_columns, nnue_record,
                                       nnue_reject_reason)
from fiveaichess.trainingsdata.voortgang import Voortgang

W, B = chess.WHITE, chess.BLACK
BUCKETS = 64
DELEN = ("train", "val", "test")
MAX_VERPLAATST = 2  # hooguit zoveel pionnen van hun beginveld: de split gaat per stelling (anders één reuzengroep)
MASK63 = (1 << 63) - 1
SQL_SLEUTEL = "array_to_string(list_slice(string_split(fen, ' '), 1, 4), ' ')"  # de FEN zonder zetnummers, zoals _key


def _q(s) -> str:
    return str(s).replace("'", "''")


def _logpad(root) -> Path:
    return Path(root) / "logs" / "pipeline_log.csv"


# --------------------------------------------------------------------------- stap 1: ophalen en schoonmaken
def _manifest(root: Path) -> dict:
    p = root / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"buckets": None, "bronnen": {}}


def _bewaar(root: Path, manifest: dict) -> None:
    tmp = root / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    os.replace(tmp, root / "manifest.json")


def _download(uri: str, root: Path) -> str:
    """Terugval als DuckDB hf:// niet kan lezen: het bestand lokaal ophalen (de caller verwijdert het weer)."""
    from huggingface_hub import hf_hub_download
    repo, naam = "/".join(uri[len("hf://datasets/"):].split("/")[:2]), "/".join(uri[len("hf://datasets/"):].split("/")[2:])
    return hf_hub_download(repo, naam, repo_type="dataset", local_dir=str(root / "tmp"))


def _schoon_een(con, root: Path, uri: str, min_diepte: int, buckets: int) -> dict:
    sid = hashlib.md5(Path(uri).name.encode()).hexdigest()[:8]
    for oud in (root / "schoon").glob(f"*/p{sid}_*.parquet"):  # een eerdere, afgebroken poging van deze bron
        oud.unlink()
    bestaand = any((root / "schoon").glob("*/*.parquet"))
    src = f"read_parquet('{_q(uri)}')"
    gelezen = con.execute(f"SELECT count(*) FROM {src}").fetchone()[0]
    # de diepste evaluatie per stelling (sk = 64-bit hash van de sleutel; botsingen: ~0,2 % kans op één in 300 M)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE k AS SELECT fen, cp, mate, depth, sk FROM (
        SELECT fen, cp, mate, depth, md5_number_lower({SQL_SLEUTEL}) AS sk FROM {src})
        QUALIFY row_number() OVER (PARTITION BY sk ORDER BY coalesce(depth, 0) DESC) = 1""")
    n_k, n_mat, n_ondiep = con.execute(f"""SELECT count(*), count(*) FILTER (WHERE cp IS NULL OR mate IS NOT NULL),
        count(*) FILTER (WHERE cp IS NOT NULL AND mate IS NULL AND coalesce(depth, 0) < {int(min_diepte)}) FROM k""").fetchone()
    anti = (f"ANTI JOIN (SELECT sk FROM read_parquet('{_q((root / 'schoon').as_posix())}/*/*.parquet')) e USING (sk)"
            if bestaand else "")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE w AS SELECT fen, cp::INTEGER AS cp, coalesce(depth, 0)::SMALLINT AS depth, sk,
        (sk % {int(buckets)})::SMALLINT AS bucket FROM k {anti}
        WHERE cp IS NOT NULL AND mate IS NULL AND coalesce(depth, 0) >= {int(min_diepte)}""")
    over = con.execute("SELECT count(*) FROM w").fetchone()[0]
    con.execute(f"COPY w TO '{_q((root / 'schoon').as_posix())}' (FORMAT parquet, COMPRESSION zstd, PARTITION_BY (bucket), "
                f"FILENAME_PATTERN 'p{sid}_{{uuid}}', APPEND)")
    return {"gelezen": gelezen, "dubbel": gelezen - n_k, "mat": n_mat, "te_ondiep": n_ondiep,
            "al_aanwezig": n_k - n_mat - n_ondiep - over, "over": over}


def schoon_maken(root, bronnen: list[str], min_diepte: int = 20, buckets: int = BUCKETS, geheugen: str = "10GB",
                 threads: int | None = None) -> dict:
    """Stap 1. `bronnen` zijn parquet-paden of hf://datasets/...-adressen. Bronnen die in het manifest staan worden
    overgeslagen; een nieuwe bron voegt alleen stellingen toe die er nog niet in zitten.
    shortcut: een diepere evaluatie van een stelling die al bestaat vervangt de oude niet; upgrade: opnieuw ophalen."""
    import duckdb
    root = Path(root)
    (root / "tmp").mkdir(parents=True, exist_ok=True)
    manifest = _manifest(root)
    if manifest["buckets"] not in (None, buckets):
        raise ValueError(f"manifest.json gebruikt {manifest['buckets']} buckets, niet {buckets}")
    manifest["buckets"] = buckets
    todo = [b for b in bronnen if Path(b).name not in manifest["bronnen"]]
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{geheugen}'; SET temp_directory='{_q((root / 'tmp').as_posix())}'")
    if threads:
        con.execute(f"SET threads={int(threads)}")
    v = Voortgang("ophalen", len(todo), _logpad(root), eenheid=" bestanden")
    for uri in todo:
        lokaal = None
        try:
            try:
                stats = _schoon_een(con, root, uri, min_diepte, buckets)
            except duckdb.Error:
                if not uri.startswith("hf://"):
                    raise
                lokaal = _download(uri, root)
                stats = _schoon_een(con, root, lokaal, min_diepte, buckets)
        finally:
            if lokaal:
                Path(lokaal).unlink(missing_ok=True)
        manifest["bronnen"][Path(uri).name] = {**stats, "min_diepte": min_diepte}
        _bewaar(root, manifest)
        v.tel(1, stats["over"], {k: stats[k] for k in ("mat", "te_ondiep", "dubbel", "al_aanwezig")}, gelezen=stats["gelezen"])
    return v.sluit()


# --------------------------------------------------------------------------- stap 2: kenmerken, indices en deel
def _schema(kenmerken: str) -> pa.Schema:
    mg, eg, _ = nnue_columns(kenmerken)
    f32 = [(k, pa.float32()) for k in ("fase", "p", "koningsschaal", "schaal", "mopup") + mg + eg]
    return pa.schema([("fen", pa.string()), ("cp_zet", pa.int16())] + f32[:5]
                     + [("onvoldoende", pa.int8()), ("opening_bezig", pa.bool_())] + f32[5:]
                     + [("zet", pa.list_(pa.int16(), 32)), ("ander", pa.list_(pa.int16(), 32)), ("zobrist", pa.uint64()),
                        ("splitsleutel", pa.int64()), ("uitz", pa.bool_()), ("deel", pa.int8())])


def _vast(lijsten) -> pa.Array:
    a = np.full((len(lijsten), 32), PAD, np.int16)
    for i, lijst in enumerate(lijsten):
        a[i, :len(lijst)] = lijst
    return pa.FixedSizeListArray.from_arrays(pa.array(a.ravel()), 32)


def _bouw(cols: dict, kenmerken: str) -> pa.Table:
    """Tabel in het schema van stap 2 uit kolommen (lijsten of numpy-arrays) per naam."""
    schema, arrays = _schema(kenmerken), []
    for veld in schema:
        if pa.types.is_fixed_size_list(veld.type):
            arrays.append(_vast(cols[veld.name]))
        else:
            v = cols[veld.name]
            a = pa.array(v, type=veld.type) if isinstance(v, list) else pa.array(v)  # een lijst: het type meegeven (uint64 past niet in int64)
            arrays.append(a if a.type == veld.type else a.cast(veld.type, safe=False))
    return pa.Table.from_arrays(arrays, schema=schema)


def split_key(board: chess.Board, zobrist: int) -> tuple[int, bool]:
    """(splitsleutel, per stelling). Stellingen uit dezelfde partij delen meestal hun pionnen en materiaal, dus de
    sleutel is een hash daarvan. Hooguit MAX_VERPLAATST pionnen van het beginveld: dan is de sleutel de stelling zelf."""
    moved = 16 - chess.popcount(board.pawns & board.occupied_co[W] & chess.BB_RANK_2) \
        - chess.popcount(board.pawns & board.occupied_co[B] & chess.BB_RANK_7)
    if moved <= MAX_VERPLAATST:
        return zobrist & MASK63, True
    counts = [chess.popcount(bb & board.occupied_co[c]) for c in (W, B)
              for bb in (board.knights, board.bishops, board.rooks, board.queens)]
    raw = struct.pack("<QQ8B", board.pawns & board.occupied_co[W], board.pawns & board.occupied_co[B], *counts)
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little") & MASK63, False


def deel_van(sleutel: int) -> int:
    r = sleutel % 100
    return 0 if r < 80 else 1 if r < 90 else 2


def _extras(board: chess.Board) -> dict:
    """Wat bij de kenmerken van `nnue_record` komt: fase, openingsvlag, NNUE-indices, hash en deel."""
    fase = phase_value(board)
    zob = chess.polyglot.zobrist_hash(board)
    sleutel, uitz = split_key(board, zob)
    zet, ander = indices(board)
    return {"fase": fase, "opening_bezig": fase >= 1.0 and _opening_not_done(board), "zet": zet, "ander": ander,
            "zobrist": zob, "splitsleutel": sleutel, "uitz": uitz, "deel": deel_van(sleutel)}


def _verwerk_shard(taak):
    """Werk voor één schoon-shard (op moduleniveau, zodat multiprocessing op Windows het kan oproepen)."""
    pad_in, pad_uit, kenmerken, cp_van, clip = taak
    t = lees_tabel(pad_in, ["fen", "cp"])
    rijen, redenen = [], Counter()
    for fen, cp in zip(t["fen"].to_pylist(), t["cp"].to_pylist()):
        try:
            board = chess.Board(fen)
        except ValueError:
            redenen["ongeldige_fen"] += 1
            continue
        if not board.is_valid() or board.is_game_over() or insufficient_material(board):
            redenen["onbruikbare_stelling"] += 1
            continue
        reden = nnue_reject_reason(board)
        if reden:
            redenen[reden] += 1
            continue
        cp_wit = max(-clip, min(clip, cp if cp_van == "wit" or board.turn == W else -cp))
        rec = nnue_record(board, cp_wit, kenmerken)
        rec.update(_extras(board))
        rijen.append(rec)
    random.Random(int(hashlib.md5(Path(pad_in).name.encode()).hexdigest(), 16)).shuffle(rijen)
    tabel = _bouw({k: [r[k] for r in rijen] for k in _schema(kenmerken).names}, kenmerken)
    tabel = tabel.replace_schema_metadata({"stats": json.dumps({"gelezen": len(t), "over": len(rijen), "redenen": dict(redenen)})})
    Path(pad_uit).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(pad_uit) + ".tmp")
    pq.write_table(tabel, tmp, compression="zstd")
    os.replace(tmp, pad_uit)  # het uitvoerbestand bestaat pas als de shard helemaal klaar is
    return len(t), len(rijen), dict(redenen)


def kenmerken_maken(root, kenmerken: str = "volledig", cp_van: str = "wit", workers: int = 1, clip: int = 1000,
                    max_shards: int | None = None) -> dict:
    """Stap 2. Shards waarvan het uitvoerbestand bestaat worden overgeslagen: een afgebroken run gaat verder."""
    root = Path(root)
    uit = root / "kenmerken" / kenmerken
    taken = [(s, uit / s.parent.name / s.name, kenmerken, cp_van, clip) for s in sorted((root / "schoon").glob("*/*.parquet"))
             if not (uit / s.parent.name / s.name).exists()]
    taken = taken[:max_shards] if max_shards else taken
    v = Voortgang(f"kenmerken ({kenmerken})", sum(pq.ParquetFile(t[0]).metadata.num_rows for t in taken), _logpad(root))
    pool = multiprocessing.get_context("spawn").Pool(workers) if workers > 1 else None  # spawn: zoals op Windows
    try:
        for n_in, n_uit, redenen in (pool.imap_unordered(_verwerk_shard, taken) if pool else map(_verwerk_shard, taken)):
            v.tel(n_in, n_uit, redenen)
    finally:
        if pool:
            pool.terminate()
    return v.sluit()


# --------------------------------------------------------------------------- stap 3: lekcontrole
def _kind_hashes(fens: list[str]) -> tuple[list[int], list[int]]:
    ouder, kind = [], []
    for i, fen in enumerate(fens):
        board = chess.Board(fen)
        for move in list(board.legal_moves):
            board.push(move)
            ouder.append(i)
            kind.append(chess.polyglot.zobrist_hash(board))
            board.pop()
    return ouder, kind


def _met_buur(con, kenm_bron: str, bron_delen: str, doel_delen: str, steekproef: int, pool) -> tuple[float, int]:
    """Aandeel stellingen uit `bron_delen` (steekproef) waarvan een zet verder in `doel_delen` staat."""
    fens = [r[0] for r in con.execute(f"SELECT fen FROM (SELECT fen FROM {kenm_bron} WHERE deel IN ({bron_delen})) USING SAMPLE {int(steekproef)} ROWS").fetchall()]
    if not fens:
        return 0.0, 0
    stukken = [fens[i:i + 20_000] for i in range(0, len(fens), 20_000)]
    delen = pool.map(_kind_hashes, stukken) if pool else [_kind_hashes(s) for s in stukken]
    ouder = np.concatenate([np.asarray(o, np.int64) + i * 20_000 for i, (o, _) in enumerate(delen)])
    kind = np.concatenate([np.asarray(k, np.uint64) for _, k in delen])
    con.register("kids", pa.table({"o": pa.array(ouder), "z": pa.array(kind)}))
    n = con.execute(f"SELECT count(DISTINCT k.o) FROM kids k JOIN {kenm_bron} t ON t.zobrist = k.z WHERE t.deel IN ({doel_delen})").fetchall()[0][0]
    con.unregister("kids")
    return n / len(fens), len(fens)


def controle(root, kenmerken: str = "volledig", steekproef: int = 1_000_000, workers: int = 1, geheugen: str = "10GB") -> dict:
    """Stap 3: hoe goed houdt de split train gescheiden van val en test? Exacte controle op 1 ply, met hashes."""
    import duckdb
    root = Path(root)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{geheugen}'; SET temp_directory='{_q((root / 'tmp').as_posix())}'")
    con.execute(f"CREATE VIEW kenm AS SELECT fen, zobrist, deel, splitsleutel, uitz FROM "
                f"read_parquet('{_q((root / 'kenmerken' / kenmerken).as_posix())}/**/*.parquet')")
    n, n_uitz = con.execute("SELECT count(*), count(*) FILTER (WHERE uitz) FROM kenm").fetchone()
    per_deel = dict(con.execute("SELECT deel, count(*) FROM kenm GROUP BY deel").fetchall())
    grootste = con.execute("SELECT coalesce(max(c), 0) FROM (SELECT count(*) c FROM kenm WHERE NOT uitz GROUP BY splitsleutel)").fetchone()[0]
    pool = multiprocessing.get_context("spawn").Pool(workers) if workers > 1 else None
    try:
        a, na = _met_buur(con, "kenm", "1, 2", "0", steekproef, pool)
        b, nb = _met_buur(con, "kenm", "0", "1, 2", steekproef, pool)
    finally:
        if pool:
            pool.terminate()
    return {"rijen": n, "per_deel": {DELEN[d]: c for d, c in sorted(per_deel.items())}, "per_stelling_gesplitst": n_uitz / max(1, n),
            "grootste_splitsleutel": grootste / max(1, n), "val_test_met_train_kind": a, "train_met_val_test_kind": b,
            "steekproef": (na, nb)}


# --------------------------------------------------------------------------- stap 4: export naar memmap
def _nieuw(pad: Path, dtype, shape):
    if 0 in shape:  # een lege memmap kan niet
        np.save(pad, np.zeros(shape, dtype))
        return np.load(pad)
    return np.lib.format.open_memmap(pad, mode="w+", dtype=dtype, shape=shape)


def _masker(t, filter: str | None) -> np.ndarray:
    if filter == "middenspel":  # de rijen voor de middenspelnetwerken van ticket 13
        return (t["fase"].to_numpy() >= cfg.EG_BLEND_FROM) & ~t["opening_bezig"].to_numpy(zero_copy_only=False).astype(bool)
    return np.ones(len(t), bool)


def exporteer(bron, uit, kenmerken: str = "volledig", filter: str | None = None, seed: int = 1, max_val: int = 3_000_000,
              max_test: int = 3_000_000, log_pad=None) -> dict:
    """Stap 4. `max_val` en `max_test` kappen val en test af (0 = alles): de rijen zijn geschud, dus de eerste N volstaan."""
    bron, uit = Path(bron), Path(uit)
    mg, eg, _ = nnue_columns(kenmerken)
    king = np.array([k[3:] in cfg.MG_KING_KEYS for k in mg])
    shards = sorted(bron.rglob("*.parquet"))
    random.Random(seed).shuffle(shards)
    budget = {0: float("inf"), 1: max_val or float("inf"), 2: max_test or float("inf")}
    teller, plan, eg_train = {0: 0, 1: 0, 2: 0}, [], 0
    for s in shards:  # eerste ronde: tellen (alleen vier kolommen)
        t = lees_tabel(s, ["deel", "fase", "opening_bezig", "p"])
        keep, deel, p = _masker(t, filter), t["deel"].to_numpy(), t["p"].to_numpy()
        nemen = {}
        for d in range(3):
            idx = np.flatnonzero(keep & (deel == d))[:int(min(budget[d] - teller[d], len(t)))]
            nemen[d] = len(idx)
            teller[d] += len(idx)
            eg_train += int((p[idx] > 0.5).sum()) if d == 0 else 0
        plan.append((s, nemen))
    # eindspel: gewicht in plaats van kopieën, zodat het aandeel in train NNUE_MIN_EG_SHARE wordt
    s_eg = NNUE_MIN_EG_SHARE
    factor = s_eg * (teller[0] - eg_train) / ((1 - s_eg) * eg_train) if eg_train and eg_train / max(1, teller[0]) < s_eg else 1.0
    sets = {}
    for d, naam in enumerate(DELEN):
        mapje = uit / naam
        mapje.mkdir(parents=True, exist_ok=True)
        n = teller[d]
        sets[d] = {"mg": _nieuw(mapje / "mg.npy", np.float16, (n, len(mg))), "eg": _nieuw(mapje / "eg.npy", np.float16, (n, len(eg))),
                   "extra": _nieuw(mapje / "extra.npy", np.float16, (n, 4)), "zet": _nieuw(mapje / "zet.npy", np.int16, (n, 32)),
                   "ander": _nieuw(mapje / "ander.npy", np.int16, (n, 32)), "cp": _nieuw(mapje / "cp.npy", np.int16, (n,))}
    sets[0]["gewicht"] = _nieuw(uit / "train" / "gewicht.npy", np.float16, (teller[0],))
    fen_val = open(uit / "val" / "fen.txt", "w", encoding="utf-8")
    v = Voortgang("exporteren", sum(teller.values()), log_pad)
    pos = {0: 0, 1: 0, 2: 0}
    for s, nemen in plan:
        if not any(nemen.values()):
            continue
        t = lees_tabel(s)
        keep, deel = _masker(t, filter), t["deel"].to_numpy()
        for d in range(3):
            idx = np.flatnonzero(keep & (deel == d))[:nemen[d]]
            if not len(idx):
                continue
            sub = t.take(pa.array(idx))
            a, b = pos[d], pos[d] + len(idx)
            col = lambda name: sub[name].to_numpy()  # noqa: E731
            mgm = np.stack([col(k) for k in mg], 1)
            mgm[:, king] *= col("koningsschaal")[:, None]  # zoals NnueDataset: de koningskenmerken met de koningsschaal
            sets[d]["mg"][a:b] = mgm
            sets[d]["eg"][a:b] = np.stack([col(k) for k in eg], 1)
            sets[d]["extra"][a:b] = np.stack([col(k) for k in ("p", "schaal", "mopup", "onvoldoende")], 1)
            for naam in ("zet", "ander"):
                sets[d][naam][a:b] = sub[naam].combine_chunks().flatten().to_numpy().reshape(-1, 32)
            sets[d]["cp"][a:b] = col("cp_zet")
            if d == 0:
                sets[0]["gewicht"][a:b] = np.where(col("p") > 0.5, factor, 1.0)
            if d == 1:
                fen_val.write("".join(f + "\n" for f in sub["fen"].to_pylist()))
            pos[d] = b
        v.tel(sum(nemen.values()))
    fen_val.close()
    for arrays in sets.values():
        for arr in arrays.values():
            if hasattr(arr, "flush"):
                arr.flush()
    meta = {"kenmerken": kenmerken, "mg": list(mg), "eg": list(eg), "rijen": {n: teller[d] for d, n in enumerate(DELEN)},
            "eg_factor": factor, "filter": filter, "seed": seed, "max_val": max_val, "max_test": max_test,
            "bron_shards": len(shards), "datum": datetime.datetime.now().isoformat(timespec="seconds")}
    (uit / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    v.sluit()
    return meta


# --------------------------------------------------------------------------- oude csv's
def _extras_fen(fen: str) -> dict:
    return _extras(chess.Board(fen))


def csv_omzetten(csv_pad, uit, kenmerken: str = "volledig", workers: int = 1) -> int:
    """Een oude nnue_klaar*.csv naar het schema van stap 2: indices en hashes uit de FEN, groep en deel zoals ze waren,
    herhaalde eindspelrijen eruit (de eerste van elke FEN blijft). De volgorde blijft gelijk."""
    mg, eg, _ = nnue_columns(kenmerken)
    t = lees_tabel(csv_pad)
    ontbreekt = [c for c in ("fen", "cp_zet", "p", "koningsschaal", "schaal", "mopup", "onvoldoende", "groep", "deel") + mg + eg
                 if c not in t.column_names]
    if ontbreekt:
        raise ValueError(f"{csv_pad}: kolommen ontbreken voor kenmerkset '{kenmerken}': {ontbreekt}")
    gezien, keep = set(), []
    for i, fen in enumerate(t["fen"].to_pylist()):
        if fen not in gezien:
            gezien.add(fen)
            keep.append(i)
    t = t.take(pa.array(keep))
    fens = t["fen"].to_pylist()
    pool = multiprocessing.get_context("spawn").Pool(workers) if workers > 1 else None
    try:
        extras = list(pool.imap(_extras_fen, fens, chunksize=2000) if pool else map(_extras_fen, fens))
    finally:
        if pool:
            pool.terminate()
    cols = {k: [e[k] for e in extras] for k in ("fase", "opening_bezig", "zet", "ander", "zobrist")}
    cols.update({k: t[k].to_numpy() for k in ("fen", "cp_zet", "p", "koningsschaal", "schaal", "mopup", "onvoldoende") + mg + eg})
    cols["fen"] = fens
    cols["splitsleutel"] = t["groep"].to_numpy()
    cols["uitz"] = [False] * len(fens)
    cols["deel"] = [DELEN.index(d) for d in t["deel"].to_pylist()]
    uit = Path(uit)
    uit.mkdir(parents=True, exist_ok=True)
    pq.write_table(_bouw(cols, kenmerken), uit / "oud.parquet", compression="zstd")
    return len(fens)
