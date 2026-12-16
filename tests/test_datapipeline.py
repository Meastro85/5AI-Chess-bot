"""Tests voor spec_datapipeline_300m: schoonmaken, kenmerken, split, lekcontrole, export, memmap en voortgang."""
import csv
import json
import random
from collections import Counter

import chess
import pytest

np = pytest.importorskip("numpy")
duckdb = pytest.importorskip("duckdb")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from fiveaichess import pipeline  # noqa: E402
from fiveaichess.data_io import lees_tabel  # noqa: E402
from fiveaichess.heuristics.nnue import PAD, indices  # noqa: E402
from fiveaichess.nn.data import NnueDataset, NnueMemmapDataset  # noqa: E402
from fiveaichess.nn.learners import Batches  # noqa: E402
from fiveaichess.training_data import NNUE_MIN_EG_SHARE, nnue_columns, nnue_record  # noqa: E402
from fiveaichess.voortgang import LOG_KOLOMMEN, Voortgang  # noqa: E402

BUCKETS = 4


def middenspel_fens(count, seed=0):
    rng, out = random.Random(seed), set()
    while len(out) < count:
        board = chess.Board()
        for _ in range(rng.randint(16, 50)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        out.add(board.fen())
    return sorted(out)


def eindspel_fens(count, seed=1):
    rng, out = random.Random(seed), set()
    while len(out) < count:
        sq = rng.sample(range(64), 5)
        if not all(1 <= chess.square_rank(s) <= 6 for s in sq[3:]):
            continue
        board = chess.Board(None)
        for s, piece in zip(sq, "KkRPp"):
            board.set_piece_at(s, chess.Piece.from_symbol(piece))
        board.turn = rng.choice([True, False])
        if board.is_valid() and not board.is_check():
            out.add(board.fen())
    return sorted(out)


def schrijf_bron(pad, rijen):
    """rijen: (fen, cp, mate, depth)."""
    pq.write_table(pa.table({"fen": [r[0] for r in rijen], "cp": pa.array([r[1] for r in rijen], pa.int32()),
                             "mate": pa.array([r[2] for r in rijen], pa.int32()), "depth": pa.array([r[3] for r in rijen], pa.int32())}), pad)
    return str(pad)


def nep_bron(pad, fens, seed=3):
    rng = random.Random(seed)
    return schrijf_bron(pad, [(f, rng.randint(-300, 300), None, 30) for f in fens])


def schoon_rijen(root):
    t = lees_tabel(root / "schoon")
    return {f.split(" ")[0] + " " + " ".join(f.split(" ")[1:4]): (c, d) for f, c, d in zip(t["fen"].to_pylist(), t["cp"].to_pylist(), t["depth"].to_pylist())}


def test_schoon_filtert_en_houdt_de_diepste(tmp_path):
    a, b, c, d, e = middenspel_fens(5)
    bron = schrijf_bron(tmp_path / "bron1.parquet", [
        (a, 10, None, 30), (a.rsplit(" ", 2)[0] + " 7 12", 50, None, 40),  # dezelfde stelling, ander zetnummer: de diepste blijft
        (b, None, None, 30),                                               # cp ontbreekt
        (c, None, 3, 60),                                                  # mat
        (d, 5, None, 10),                                                  # te ondiep
        (e, 7, None, 25)])
    r = pipeline.schoon_maken(tmp_path, [bron], min_diepte=20, buckets=BUCKETS)
    assert r["gelezen"] == 6 and r["over"] == 2
    assert r["redenen"] == {"mat": 2, "te_ondiep": 1, "dubbel": 1, "al_aanwezig": 0}
    sleutel = lambda f: " ".join(f.split()[:4])  # noqa: E731
    assert schoon_rijen(tmp_path) == {sleutel(a): (50, 40), sleutel(e): (7, 25)}


def test_schoon_is_hervatbaar_en_voegt_alleen_nieuwe_toe(tmp_path):
    fens = middenspel_fens(8)
    een = nep_bron(tmp_path / "een.parquet", fens[:5])
    pipeline.schoon_maken(tmp_path, [een], buckets=BUCKETS)
    voor = schoon_rijen(tmp_path)
    pipeline.schoon_maken(tmp_path, [een], buckets=BUCKETS)  # tweede keer: overgeslagen
    assert schoon_rijen(tmp_path) == voor
    twee = schrijf_bron(tmp_path / "twee.parquet", [(f, 1, None, 99) for f in fens[3:]])  # fens[3:5] bestaan al, ook dieper
    r = pipeline.schoon_maken(tmp_path, [een, twee], buckets=BUCKETS)
    assert r["over"] == 3 and r["redenen"]["al_aanwezig"] == 2
    alles = schoon_rijen(tmp_path)
    assert len(alles) == 8 and all(alles[" ".join(f.split()[:4])][1] == 30 for f in fens[3:5])  # shortcut: de oude blijft staan
    with pytest.raises(ValueError):
        pipeline.schoon_maken(tmp_path, [een], buckets=8)


def test_bucket_hangt_alleen_van_de_sleutel_af(tmp_path):
    f = middenspel_fens(1)[0]
    bron = schrijf_bron(tmp_path / "b.parquet", [(f, 1, None, 30)])
    pipeline.schoon_maken(tmp_path, [bron], buckets=BUCKETS)
    for andere in (f, f.rsplit(" ", 2)[0] + " 9 40"):
        sleutel = " ".join(andere.split()[:4])
        verwacht = duckdb.connect().execute(f"SELECT md5_number_lower('{sleutel}') % {BUCKETS}").fetchone()[0]
        assert [p.parent.name for p in (tmp_path / "schoon").rglob("*.parquet")] == [f"bucket={verwacht}"]


def bouw_keten(tmp_path, n_mid=500, n_eg=120):
    """Bron met middenspel- en eindspelstellingen in twee bestanden, door stap 1 en 2."""
    fens = middenspel_fens(n_mid) + eindspel_fens(n_eg)
    random.Random(0).shuffle(fens)
    bronnen = [nep_bron(tmp_path / "een.parquet", fens[:len(fens) // 2]), nep_bron(tmp_path / "twee.parquet", fens[len(fens) // 2:])]
    pipeline.schoon_maken(tmp_path, bronnen, buckets=BUCKETS)
    return pipeline.kenmerken_maken(tmp_path, "volledig", "wit")


def test_kenmerken_kloppen_met_nnue_record_en_de_tellers_sluiten(tmp_path):
    r = bouw_keten(tmp_path)
    assert r["over"] > 100 and r["gelezen"] == r["over"] + sum(r["redenen"].values())
    t = lees_tabel(tmp_path / "kenmerken" / "volledig")
    assert t.column_names[:len(pipeline._schema("volledig").names)] == pipeline._schema("volledig").names
    mg, eg, _ = nnue_columns("volledig")
    for i in range(0, len(t), max(1, len(t) // 25)):
        fen, row = t["fen"][i].as_py(), t.slice(i, 1).to_pylist()[0]
        board = chess.Board(fen)
        rec = nnue_record(board, row["cp_zet"] if board.turn else -row["cp_zet"], "volledig")
        assert row["cp_zet"] == rec["cp_zet"] and row["p"] == pytest.approx(rec["p"], abs=1e-6)
        assert all(row[k] == pytest.approx(rec[k], rel=1e-6, abs=1e-6) for k in mg + eg)
        zet, ander = indices(board)
        assert row["zet"] == zet + [PAD] * (32 - len(zet)) and row["ander"] == ander + [PAD] * (32 - len(ander))
        assert row["deel"] == pipeline.deel_van(row["splitsleutel"])


def test_kenmerken_gaat_verder_na_onderbreking(tmp_path):
    bouw_keten(tmp_path, 120, 20)
    uit = sorted((tmp_path / "kenmerken" / "volledig").rglob("*.parquet"))
    assert len(uit) >= 2
    tijden = {p: p.stat().st_mtime_ns for p in uit}
    uit[0].unlink()
    r = pipeline.kenmerken_maken(tmp_path, "volledig", "wit")
    assert r["gelezen"] > 0 and uit[0].exists()
    assert all(p.stat().st_mtime_ns == t for p, t in tijden.items() if p != uit[0])


def test_splitsleutel():
    start = chess.Board()
    sleutel, per_stelling = pipeline.split_key(start, chess.polyglot.zobrist_hash(start))
    assert per_stelling  # de startstelling: geen pionnen verplaatst
    board = chess.Board()
    for san in ("e4", "e5", "d4", "d5", "c4", "c5"):
        board.push_san(san)
    k1, p1 = pipeline.split_key(board, chess.polyglot.zobrist_hash(board))
    board.push_san("Nf3")  # een stukzet verandert de pionnenstructuur en het materiaal niet
    k2, p2 = pipeline.split_key(board, chess.polyglot.zobrist_hash(board))
    assert not p1 and not p2 and k1 == k2 and pipeline.deel_van(k1) == pipeline.deel_van(k2)
    verdeling = Counter(pipeline.deel_van(k) for k in range(100_000))
    assert [verdeling[d] for d in range(3)] == [80_000, 10_000, 10_000]


def test_lekcontrole_vindt_een_opzettelijk_lek(tmp_path):
    p = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    kind = p.copy()
    kind.push_san("Bb5")
    ver = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
    rijen = [(p, 2), (kind, 0), (ver, 0)]
    map_ = tmp_path / "kenmerken" / "volledig"
    map_.mkdir(parents=True)
    pq.write_table(pa.table({"fen": [b.fen() for b, _ in rijen], "zobrist": pa.array([chess.polyglot.zobrist_hash(b) for b, _ in rijen], pa.uint64()),
                             "deel": pa.array([d for _, d in rijen], pa.int8()), "splitsleutel": pa.array([1, 2, 3], pa.int64()),
                             "uitz": [False, False, True]}), map_ / "x.parquet")
    r = pipeline.controle(tmp_path, "volledig", steekproef=100)
    assert r["val_test_met_train_kind"] == 1.0 and r["train_met_val_test_kind"] == 0.0
    assert r["rijen"] == 3 and r["per_stelling_gesplitst"] == pytest.approx(1 / 3)


def test_export_vormen_en_eindspelgewicht(tmp_path):
    bouw_keten(tmp_path, 700, 25)  # weinig eindspel: onder NNUE_MIN_EG_SHARE, dus met een gewicht
    meta = pipeline.exporteer(tmp_path / "kenmerken" / "volledig", tmp_path / "uit")
    mg, eg, _ = nnue_columns("volledig")
    assert all(meta["rijen"][d] > 0 for d in ("train", "val", "test"))
    for deel, n in meta["rijen"].items():
        mapje = tmp_path / "uit" / deel
        vormen = {"mg": ((n, len(mg)), np.float16), "eg": ((n, len(eg)), np.float16), "extra": ((n, 4), np.float16),
                  "zet": ((n, 32), np.int16), "ander": ((n, 32), np.int16), "cp": ((n,), np.int16)}
        for naam, (vorm, dtype) in vormen.items():
            a = np.load(mapje / f"{naam}.npy", mmap_mode="r")
            assert a.shape == vorm and a.dtype == dtype
    assert not (tmp_path / "uit" / "val" / "gewicht.npy").exists() and not (tmp_path / "uit" / "test" / "gewicht.npy").exists()
    w = np.load(tmp_path / "uit" / "train" / "gewicht.npy").astype(np.float64)
    eg_rij = np.load(tmp_path / "uit" / "train" / "extra.npy")[:, 0] > 0.5
    assert eg_rij.any() and meta["eg_factor"] > 1
    assert w[eg_rij].sum() / w.sum() == pytest.approx(NNUE_MIN_EG_SHARE, abs=0.01)
    assert len((tmp_path / "uit" / "val" / "fen.txt").read_text().splitlines()) == meta["rijen"]["val"]


def test_export_filter_middenspel_en_afkappen(tmp_path):
    bouw_keten(tmp_path)
    alles = pipeline.exporteer(tmp_path / "kenmerken" / "volledig", tmp_path / "a")
    mid = pipeline.exporteer(tmp_path / "kenmerken" / "volledig", tmp_path / "b", filter="middenspel", max_val=5, max_test=3)
    assert sum(mid["rijen"].values()) < sum(alles["rijen"].values())
    assert mid["rijen"]["val"] == 5 and mid["rijen"]["test"] == 3
    assert np.load(tmp_path / "b" / "train" / "extra.npy")[:, 0].max() == 0  # geen eindspel meer


def test_csv_omzetten_en_memmap_geven_dezelfde_tensors_als_nnuedataset(tmp_path):
    mg, eg, kolommen = nnue_columns("volledig")
    fens = middenspel_fens(60, seed=9) + eindspel_fens(20, seed=9)
    rng = random.Random(1)
    rijen = []
    for i, fen in enumerate(fens):
        board = chess.Board(fen)
        rijen.append({**nnue_record(board, rng.randint(-300, 300), "volledig"), "groep": i, "deel": ("train", "val", "test")[i % 3]})
    pad, met_herhaling = tmp_path / "nnue_klaar.csv", tmp_path / "met_herhaling.csv"
    for naam, inhoud in ((pad, rijen), (met_herhaling, rijen + [dict(rijen[0])])):  # een herhaalde rij: valt weg
        with open(naam, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=kolommen)
            writer.writeheader()
            writer.writerows(inhoud)
    assert pipeline.csv_omzetten(met_herhaling, tmp_path / "oud", "volledig") == len(fens)
    pipeline.exporteer(tmp_path / "oud", tmp_path / "uit", max_val=0, max_test=0)
    for deel in ("train", "val", "test"):
        oud, nieuw = NnueDataset(pad, deel), NnueMemmapDataset(tmp_path / "uit", deel)
        assert nieuw.mg_names == oud.mg_names and nieuw.eg_names == oud.eg_names
        assert len(oud) == len(nieuw)
        for i, (a, b) in enumerate(zip(oud.data, nieuw.data)):
            if i < 3:
                assert torch.allclose(b.float(), a, rtol=2e-3, atol=2e-2), i  # float16
            else:
                assert torch.equal(b, a), i
        assert torch.equal(nieuw.targets, oud.targets)


def test_memmap_batches_geven_elke_rij_een_keer_en_volgen_het_gewicht(tmp_path):
    bouw_keten(tmp_path, 150, 30)
    pipeline.exporteer(tmp_path / "kenmerken" / "volledig", tmp_path / "uit")
    ds = NnueMemmapDataset(tmp_path / "uit", "train")
    ds.block = 7
    ds.weights = None
    rij = lambda t: tuple(t.long().tolist())  # noqa: E731
    verwacht = Counter(rij(r) + (int(c),) for r, c in zip(ds.data[3], ds.targets[:, 0]))
    gezien = Counter()
    for (mg, eg, extra, zet, ander), cp in Batches(ds, 16, shuffle=True):
        gezien.update(rij(r) + (int(c),) for r, c in zip(zet, cp[:, 0]))
    assert gezien == verwacht
    ds.weights = torch.full((len(ds),), 2.0)
    dubbel = Counter()
    for (_, _, _, zet, _), cp in Batches(ds, 16, shuffle=True):
        dubbel.update(rij(r) + (int(c),) for r, c in zip(zet, cp[:, 0]))
    assert dubbel == Counter({k: 2 * v for k, v in verwacht.items()})
    assert len(ds.head(10)) == 10 and len(ds.head(10).data[0]) == 10


def test_batches_stopt_netjes_bij_vroegtijdig_afbreken_en_geeft_fouten_door(tmp_path):
    bouw_keten(tmp_path, 150, 30)
    pipeline.exporteer(tmp_path / "kenmerken" / "volledig", tmp_path / "uit")
    ds = NnueMemmapDataset(tmp_path / "uit", "train")
    ds.block = 7
    n_rijen = len(ds)
    for _ in range(3):  # afbreken na één batch laat geen thread hangen en de volgende epoch werkt gewoon
        it = iter(Batches(ds, 16, shuffle=True))
        next(it)
        it.close()
    assert sum(len(cp) for _, cp in Batches(ds, 16, shuffle=True)) >= n_rijen
    b = Batches(ds, 16, shuffle=True)
    b.device = torch.device("cpu")  # het GPU-pad (buffer naar device, daar snijden) draait ook op de CPU
    assert sum(len(cp) for _, cp in b) >= n_rijen
    ds.weights = torch.zeros(5)  # fout in de thread (verkeerde lengte) komt in de trainlus aan
    with pytest.raises(Exception):
        list(Batches(ds, 16, shuffle=True))


def test_memmap_met_een_leeg_deel_geeft_een_duidelijke_fout(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "meta.json").write_text(json.dumps({"rijen": {"train": 0}, "mg": [], "eg": []}))
    with pytest.raises(ValueError, match="geen rijen"):
        NnueMemmapDataset(tmp_path, "train")


def test_lees_tabel_leest_csv_en_parquet(tmp_path):
    (tmp_path / "a.csv").write_text("x,y\n1,2\n3,4\n")
    pq.write_table(pa.table({"x": [1, 3], "y": [2, 4]}), tmp_path / "a.parquet")
    for pad in (tmp_path / "a.csv", tmp_path / "a.parquet", tmp_path):
        assert lees_tabel(pad, ["y"]).to_pydict() == {"y": [2, 4]} if pad != tmp_path else True


def test_voortgang_schrijft_het_log(tmp_path):
    v = Voortgang("test", 100, tmp_path / "log" / "p.csv", interval=0)
    v.tel(40, 30, {"a": 5})
    v.tel(60, 50, {"a": 5, "b": 5})
    r = v.sluit()
    assert r["gelezen"] == 100 and r["over"] == 80 and r["redenen"] == {"a": 10, "b": 5}
    rijen = list(csv.reader(open(tmp_path / "log" / "p.csv", encoding="utf-8")))
    assert tuple(rijen[0]) == LOG_KOLOMMEN and len(rijen) >= 3 and rijen[-1][1:4] == ["test", "100", "80"]


def test_voortgang_gaat_door_als_het_logbestand_niet_te_schrijven_is(tmp_path):
    (tmp_path / "p.csv").mkdir()  # een map op de plaats van het bestand: open() mislukt, zoals bij een vergrendeld bestand
    v = Voortgang("test", 10, tmp_path / "p.csv", interval=0)
    v.tel(10, 10)
    assert v.sluit()["gelezen"] == 10
