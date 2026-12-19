"""Tests voor spec 10, stap 3 en 4: NnueModel, NnueDataset, de NNUE-inputs en train_nnue.py."""
import csv
import json
import random

import chess
import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from fiveaichess.heuristics.endgame import evaluate_game  # noqa: E402
from fiveaichess.heuristics.nnue import PAD, indices  # noqa: E402
from fiveaichess.nn.data import NnueDataset  # noqa: E402
from fiveaichess.nn.models import NnueModel  # noqa: E402
from fiveaichess.trainingsdata.training_data import NNUE_COLUMNS, nnue_record  # noqa: E402
from scripts.training.train_nnue import current_weights, main, seen_positions  # noqa: E402

ENDGAMES = ["8/5pk1/8/8/8/8/5PPP/R5K1 w - - 0 1", "4k3/4b3/4p3/8/8/4P3/4B3/4K3 b - - 0 1",  # ongelijke lopers
            "3qkb2/5ppp/8/8/8/8/5PPP/3QKB2 w - - 0 1",  # fase 0,42: menging (index 2: train)
            "8/8/4k3/8/8/2B5/8/4K1N1 w - - 0 1", "6k1/5ppp/8/8/3r4/8/5PPP/3R2K1 b - - 0 1"]


def positions(count=40, seed=2):
    rng = random.Random(seed)
    out = list(ENDGAMES)
    while len(out) < count:
        board = chess.Board()
        for _ in range(rng.randint(6, 80)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over():
            out.append(board.fen())
    return out


def write_csv(path, fens, kenmerken="goedkoop"):
    from fiveaichess.trainingsdata.training_data import nnue_columns
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=nnue_columns(kenmerken)[2])
        w.writeheader()
        for i, fen in enumerate(fens):
            rec = nnue_record(chess.Board(fen), 30.0 * (i % 9 - 4), kenmerken)
            w.writerow({**rec, "groep": i, "deel": "val" if i % 5 == 0 else "test" if i % 5 == 1 else "train"})


def new_model(nnue=False, scales=None):
    scales = scales or (torch.ones(16), torch.ones(10))
    return NnueModel(*scales, *current_weights(), nnue=nnue)


def batch(n=6, seed=0):
    rng = random.Random(seed)
    boards = [chess.Board(f) for f in positions(n, seed=seed)]
    zet, ander = zip(*(indices(b) for b in boards))
    pad = lambda rows: torch.tensor([r + [PAD] * (32 - len(r)) for r in rows])  # noqa: E731
    return boards, pad(zet), pad(ander)


# ------------------------------------------------------------------ NNUE-inputs
def test_start_position_has_32_inputs_per_perspective():
    zet, ander = indices(chess.Board())
    assert len(zet) == len(ander) == 32 and len(set(zet)) == 32
    assert sorted(zet) == sorted(ander)  # de beginstelling is symmetrisch: beide kanten zien hetzelfde


@pytest.mark.parametrize("fen", positions(15, seed=4))
def test_inputs_of_white_to_move_equal_black_to_move_in_the_mirrored_position(fen):
    board = chess.Board(fen)
    assert [sorted(x) for x in indices(board)] == [sorted(x) for x in indices(board.mirror())]


def test_castling_en_passant_and_promotion_give_the_expected_indices():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    board.push_san("O-O")  # wit: koning g1, toren f1
    zet, ander = indices(board)  # zwart aan zet
    assert (6 - 1) * 64 + chess.G1 in ander and (4 - 1) * 64 + chess.F1 in ander  # wit: de echte velden
    assert (6 - 1 + 6) * 64 + (chess.G1 ^ 56) in zet  # zwart ziet de witte koning gespiegeld, als tegenstander

    board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    board.push_san("exd6")  # en passant: de zwarte pion op d5 verdwijnt
    zet, ander = indices(board)
    assert (1 - 1 + 6) * 64 + (chess.D5 ^ 56) not in zet  # zwart aan zet: zijn eigen pion op d5 is weg
    assert (1 - 1 + 6) * 64 + (chess.D6 ^ 56) in zet and (1 - 1) * 64 + chess.D6 in ander

    board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    board.push_san("a8=Q")
    _, ander = indices(board)  # wit is nu de andere kant
    assert (5 - 1) * 64 + chess.A8 in ander and (1 - 1) * 64 + chess.A7 not in ander


# ------------------------------------------------------------------ model
def test_embedding_bag_equals_a_dense_matrix_product():
    model = new_model(nnue=True)
    _, zet, _ = batch()
    dense = torch.zeros(len(zet), 768)
    for i, row in enumerate(zet.tolist()):
        dense[i, [x for x in row if x != PAD]] = 1
    acc = model.layer_acc(zet.long()) + model.bias_acc
    assert torch.allclose(acc, dense @ model.layer_acc.weight[:768] + model.bias_acc, atol=1e-6)


def test_model_at_the_start_is_exactly_the_heuristic(tmp_path):
    fens = positions()
    write_csv(tmp_path / "d.csv", fens)
    ds = NnueDataset(tmp_path / "d.csv", "train")
    scales = tuple(torch.rand(x.shape[1]) + 0.5 for x in ds.data[:2])
    expected = [evaluate_game(chess.Board(f)) for i, f in enumerate(fens) if i % 5 > 1]
    for nnue in (False, True):  # met de NNUE aan, maar de koppen op nul
        assert new_model(nnue, scales)(*ds.data)[:, 0].tolist() == pytest.approx(expected, abs=1e-3)
    assert any(0 < p < 1 for p in ds.data[2][:, 0].tolist())  # de menging wordt ook echt getest


def test_insufficient_material_gives_zero_endgame():
    model = NnueModel(torch.ones(16), torch.ones(10), torch.ones(16), torch.ones(10))
    extra = torch.tensor([[1.0, 1.0, 0.0, 1.0]])  # p = 1, onvoldoende materiaal
    assert model(torch.ones(1, 16), torch.ones(1, 10), extra, None, None).item() == 0.0


@pytest.mark.parametrize("freeze", ["freeze_linear", "freeze"])
def test_after_freeze_a_training_step_changes_nothing_frozen(freeze):
    model = new_model(nnue=True)
    getattr(model, freeze)()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    trainable = [p for p in model.parameters() if p.requires_grad]
    _, zet, ander = batch()
    out = model(torch.randn(len(zet), 16), torch.randn(len(zet), 10), torch.rand(len(zet), 4), zet, ander)
    if trainable:
        opt = torch.optim.Adam(trainable, lr=0.1)
        out.pow(2).sum().backward()
        opt.step()
    after = model.state_dict()
    for k in ("linear_mg.weight", "linear_eg.weight") if freeze == "freeze_linear" else before:
        assert torch.equal(before[k], after[k]), k
    assert freeze == "freeze_linear" or not out.requires_grad


def test_mirrored_position_gives_the_same_heads():
    torch.manual_seed(0)
    model = new_model(nnue=True)
    for layer in (model.layer_mg, model.layer_eg):
        torch.nn.init.normal_(layer.weight)
    boards, zet, ander = batch(8, seed=6)
    _, zet_m, ander_m = zip(*[(None, *indices(b.mirror())) for b in boards])
    pad = lambda rows: torch.tensor([list(r) + [PAD] * (32 - len(r)) for r in rows])  # noqa: E731
    a, b = model.heads(zet, ander), model.heads(pad(zet_m), pad(ander_m))
    assert all(torch.allclose(x, y, atol=1e-4) for x, y in zip(a, b))


def test_dataset_reads_only_its_part_and_caches(tmp_path):
    write_csv(tmp_path / "d.csv", positions(10))
    ds = NnueDataset(tmp_path / "d.csv", "val")
    assert len(ds) == 2 and [d.shape[1] for d in ds.data] == [16, 10, 4, 32, 32] and ds.targets.shape == (2, 1)
    assert (tmp_path / "d.val.pt").is_file()
    again = NnueDataset(tmp_path / "d.csv", "val")
    assert all(torch.equal(a, b) for a, b in zip(ds.data, again.data))
    with pytest.raises(ValueError):
        NnueDataset(tmp_path / "d.csv", "geen")


# ------------------------------------------------------------------ script
def numpy_forward(data, board):
    """De export lezen zoals de bot het in stap 5 zal doen: rijen optellen, clip, layer2, clip, twee koppen."""
    lagen = {l["naam"]: l for l in data["lagen"]}
    w1, b1 = np.array(lagen["layer_acc"]["gewicht"]), np.array(lagen["layer_acc"]["bias"])
    zet, ander = indices(board)
    h1 = np.clip(np.concatenate([w1[zet].sum(0) + b1, w1[ander].sum(0) + b1]), 0, 1)
    h2 = np.clip(np.array(lagen["layer2"]["gewicht"]) @ h1 + np.array(lagen["layer2"]["bias"]), 0, 1)
    return [(np.array(lagen[n]["gewicht"]) @ h2 + np.array(lagen[n]["bias"])).item() for n in ("layer_mg", "layer_eg")]


def test_train_script_both_steps_and_export(tmp_path, monkeypatch):
    write_csv(tmp_path / "d.csv", positions(80))
    monkeypatch.chdir(tmp_path)
    data = str(tmp_path / "d.csv")
    r = main(["--stap", "lineair", "--data", data, "--epochs", "3", "--batch-size", "16"])
    assert r["resultaat"]["val"]["verlies"] <= r["a0"]["val"]["verlies"] + 1e-9  # de leader is nooit slechter dan de start
    line = torch.load(tmp_path / "checkpoints/nnue/NnueModel_lineair", weights_only=True)

    r = main(["--stap", "nnue", "--data", data, "--epochs", "3", "--batch-size", "16", "--export", "--finale-test"])
    assert r["bestand"].name == "nnue_v1.json" and "test" in r["resultaat"]
    exported = json.loads(r["bestand"].read_text(encoding="utf-8"))
    assert exported["model"] == "nnue" and exported["formaat"] == 2
    assert len(exported["lagen"][0]["gewicht"]) == 768 and len(exported["lagen"][0]["gewicht"][0]) == 64
    w_mg = torch.tensor(list(exported["gewichten_mg"].values()))
    assert torch.allclose(w_mg, line["linear_mg.weight"][0] / line["scale_mg"])  # de lineaire lijn van stap 1, onveranderd

    model = NnueModel(torch.ones(16), torch.ones(10), torch.zeros(16), torch.zeros(10), nnue=True)
    model.load_state_dict(torch.load(tmp_path / "checkpoints/nnue/NnueModel_leader", weights_only=True))
    for fen in positions(10, seed=8):
        board = chess.Board(fen)
        zet, ander = (torch.tensor([x + [PAD] * (32 - len(x))]) for x in indices(board))
        torch_heads = [h.item() for h in model.heads(zet, ander)]
        assert numpy_forward(exported, board) == pytest.approx(torch_heads, abs=1e-3)


def test_seen_positions_are_train_and_val_without_move_numbers(tmp_path):
    (tmp_path / "oud.csv").write_text("fen,deel\n8/8/8/8/8/8/8/K6k w - - 3 9,train\n8/8/8/8/8/8/8/K5k1 w - - 0 1,val\n"
                                     "8/8/8/8/8/8/8/K4k2 w - - 0 1,test\n", encoding="utf-8")
    assert seen_positions(str(tmp_path / "oud.csv")) == {"8/8/8/8/8/8/8/K6k w - -", "8/8/8/8/8/8/8/K5k1 w - -"}
    assert seen_positions(str(tmp_path / "bestaat_niet.csv")) is None


def test_lr_plateau_lowers_the_learning_rate_when_validation_stalls(capsys):
    from fiveaichess.nn.learners import EvalRegressionLearner
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=2, min_lr=1e-5)
    learner = EvalRegressionLearner(model, torch.nn.MSELoss(), opt)
    learner._evaluate = lambda *a: 1.0  # val verbetert nooit
    data = type("D", (), {"dataset": [0] * 4, "__iter__": lambda self: iter([(torch.ones(4, 1), torch.ones(4, 1))])})()
    learner.folder = str(__import__("tempfile").mkdtemp())
    learner.train(data, data, epochs=4, device=torch.device("cpu"), patience=10, scheduler=sched)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)  # na 1 + 2 epochs zonder verbetering
    assert "lr = 1e-03" in capsys.readouterr().out


def test_fraction_trains_on_part_of_train_and_refuses_export(tmp_path, monkeypatch, capsys):
    write_csv(tmp_path / "d.csv", positions(80))
    monkeypatch.chdir(tmp_path)
    data = str(tmp_path / "d.csv")
    main(["--stap", "lineair", "--data", data, "--epochs", "1"])
    full = int(capsys.readouterr().out.split("train: ")[1].split()[0])
    main(["--stap", "nnue", "--data", data, "--epochs", "1", "--fractie", "0.5"])
    assert f"train: {round(full / 2)} stellingen (50%)" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--stap", "nnue", "--data", data, "--fractie", "0.5", "--export"])


def test_vast_keeps_material_at_its_start_value(tmp_path, monkeypatch):
    write_csv(tmp_path / "d.csv", positions(80))
    monkeypatch.chdir(tmp_path)
    r = main(["--stap", "lineair", "--data", str(tmp_path / "d.csv"), "--epochs", "3", "--batch-size", "16", "--vast", "material"])
    mg_start, eg_start = current_weights()
    assert r["gewichten_mg"]["mg_material"] == pytest.approx(mg_start[0].item())
    assert r["gewichten_eg"]["eg_material"] == pytest.approx(eg_start[0].item())
    assert r["gewichten_mg"]["mg_tempo"] != pytest.approx(mg_start[-1].item())  # de rest leert wel
    with pytest.raises(SystemExit):
        main(["--stap", "lineair", "--data", str(tmp_path / "d.csv"), "--vast", "bestaat_niet"])


def test_full_set_model_at_the_start_is_exactly_the_baseline(tmp_path, monkeypatch):
    from fiveaichess.heuristics import config as cfg
    fens = positions()
    write_csv(tmp_path / "v.csv", fens, "volledig")
    ds = NnueDataset(tmp_path / "v.csv", "train")
    assert [d.shape[1] for d in ds.data[:2]] == [23, 11]  # 22 kenmerken + tempo, 10 + tempo
    model = NnueModel(torch.ones(23), torch.ones(11), *current_weights(ds.mg_names, ds.eg_names), nnue=True)
    monkeypatch.setattr(cfg, "MG_FULL", True)
    expected = [evaluate_game(chess.Board(f)) for i, f in enumerate(fens) if i % 5 > 1]
    assert model(*ds.data)[:, 0].tolist() == pytest.approx(expected, abs=1e-3)


def test_nnue_step_on_other_feature_set_stops_clearly(tmp_path, monkeypatch):
    write_csv(tmp_path / "g.csv", positions(80))
    write_csv(tmp_path / "v.csv", positions(80), "volledig")
    monkeypatch.chdir(tmp_path)
    main(["--stap", "lineair", "--data", str(tmp_path / "g.csv"), "--epochs", "1"])
    with pytest.raises(SystemExit, match="andere kenmerkset"):
        main(["--stap", "nnue", "--data", str(tmp_path / "v.csv"), "--epochs", "1"])
