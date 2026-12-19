"""Tests voor ticket 13, fase 1: dataset, lineair model, learner en het vastzetten van de gewichten."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import chess
import pytest

torch = pytest.importorskip("torch")

from fiveaichess.heuristics import config as cfg  # noqa: E402
from fiveaichess.heuristics.config import set_active_mg_weights  # noqa: E402
from fiveaichess.heuristics.middlegame import evaluate_middlegame  # noqa: E402
from fiveaichess.nn.data import FEATURES, MiddlegameBoardDataset, encode_board, initial_weights, MiddlegameDataset  # noqa: E402
from fiveaichess.nn.learners import EvalRegressionLearner  # noqa: E402
from fiveaichess.nn.models import (CnnEvalModel, LinearEvalModel, MlpEvalModel, layer_changes, load_weights_json, save_cnn,  # noqa: E402
                                   save_correction, save_weights_json)
from fiveaichess.trainingsdata.dataset import _mg_vector  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FENS = ["r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1",
        "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N1P/PPP2PP1/R1BQ1RK1 b - - 0 1",
        "2kr3r/ppp2ppp/2n5/3q4/3P4/2P2N2/P4PPP/R2Q1RK1 w - - 0 1"]


def features_of(fen):
    board = chess.Board(fen)
    v = _mg_vector(board)
    return [v[k] for k in cfg.MG_WEIGHTS] + [1 if board.turn == chess.WHITE else -1]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(FEATURES) + ["cp_wit", "deel"])
        writer.writeheader()
        writer.writerows(rows)


def test_dataset_reads_only_its_part(tmp_path):
    path = tmp_path / "klaar.csv"
    write_csv(path, [{**dict(zip(FEATURES, features_of(f))), "cp_wit": 10 * i, "deel": "val" if i == 1 else "train"}
                     for i, f in enumerate(FENS)])
    train = MiddlegameDataset(path, "train")
    assert len(train) == 2 and train[0][0].shape == (23,) and train[0][1].shape == (1,)
    assert train.targets[:, 0].tolist() == [0, 20]
    with pytest.raises(ValueError):
        MiddlegameDataset(path, "test")


def test_linear_model_starts_at_the_current_evaluation(monkeypatch):
    # de volle lijn met 23 kenmerken (de bot rekent sinds spec 10 met 15): via de cnn-tak met een correctie van 0
    monkeypatch.setattr(cfg, "MG_CNN_EVAL", True)
    monkeypatch.setattr(cfg, "MG_CNN", type("Nul", (), {"predict_correction": staticmethod(lambda b: 0.0)})())
    scale = torch.rand(len(FEATURES)) + 0.5
    model = LinearEvalModel(scale, initial_weights())
    assert torch.allclose(model.weights_cp(), initial_weights())
    for fen in FENS:
        board = chess.Board(fen)
        white_eval = evaluate_middlegame(board) * (1 if board.turn == chess.WHITE else -1)
        assert model(torch.tensor([features_of(fen)])).item() == pytest.approx(white_eval, abs=1e-3)


def test_linear_model_is_symmetric():
    model = LinearEvalModel(torch.ones(len(FEATURES)), initial_weights() * torch.rand(len(FEATURES)))
    x = torch.randn(8, len(FEATURES))
    assert torch.allclose(model(-x), -model(x))


def synthetic(n=600, seed=0):
    """Kenmerken met een bekend verband: cp = 1,5 x de huidige gewichten, behalve material (blijft 1)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, len(FEATURES), generator=g) * torch.tensor([150.0] + [2.0] * (len(FEATURES) - 1))
    w_true = initial_weights() * 1.5
    w_true[0] = 1.0
    ds = torch.utils.data.TensorDataset(x, (x @ w_true).unsqueeze(1))
    ds.data, ds.targets = ds.tensors
    return ds, w_true


def train(anchor, tmp_path, frozen=("material",), epochs=150):
    ds, w_true = synthetic()
    torch.manual_seed(0)
    model = LinearEvalModel(ds.data.std(0), initial_weights())
    model.freeze(frozen)
    learner = EvalRegressionLearner(model, torch.nn.MSELoss(), torch.optim.Adam(model.parameters(), lr=0.1),
                                    anchor_lambda=anchor, w0=model.linear_layer.weight, folder=tmp_path)
    loader = torch.utils.data.DataLoader(ds, 64, shuffle=True)
    losses, _ = learner.train(loader, loader, epochs, torch.device("cpu"), patience=epochs, verbose=False)
    learner.load("leader")
    return model, losses, w_true


def test_training_lowers_the_loss_and_learns_the_weights(tmp_path):
    model, losses, w_true = train(0.0, tmp_path)
    assert losses[-1] < losses[0]
    learned = model.weights_cp()
    assert learned[0] == 1.0  # material zit vast
    assert torch.allclose(learned[1:], w_true[1:], rtol=0.2, atol=1.0)


def test_strong_anchor_keeps_the_weights_near_the_start(tmp_path):
    model, _, _ = train(1.0, tmp_path)
    assert torch.allclose(model.weights_cp(), initial_weights(), rtol=0.05, atol=0.5)


def test_export_never_overwrites_and_the_bot_can_load_it(tmp_path, monkeypatch):
    first = save_weights_json(initial_weights(), tmp_path, {"test": 1})
    second = save_weights_json(initial_weights() * 2, tmp_path, {"test": 2})
    assert (first.name, second.name) == ("mg_lineair_v1.json", "mg_lineair_v2.json")
    assert json.loads(first.read_text(encoding="utf-8"))["meta"]["test"] == 1
    for name in ("MG_WEIGHTS", "MG_TEMPO", "MG_WEIGHTS_FILE"):
        monkeypatch.setattr(cfg, name, getattr(cfg, name))
    cfg.load_mg_weights(second)
    assert cfg.MG_TEMPO == 2 * 10 and cfg.MG_WEIGHTS["bishop_pair"] == 60
    assert evaluate_middlegame(chess.Board()) == pytest.approx(20)


# --- mlp: MLP als correctie bovenop de vaste lineaire lijn

def test_residual_model_starts_equal_to_the_linear_model():
    scale = torch.rand(len(FEATURES)) + 0.5
    x = torch.randn(16, len(FEATURES))
    residual, linear = MlpEvalModel(scale, initial_weights()), LinearEvalModel(scale, initial_weights())
    assert torch.allclose(residual(x), linear(x))
    assert torch.allclose(residual.weights_cp(), initial_weights())


def test_effective_weights_equal_the_linear_weights_at_the_start():
    scale = torch.ones(len(FEATURES))
    model = MlpEvalModel(scale, initial_weights())
    x = torch.randn(50, len(FEATURES))
    assert torch.allclose(model.effective_weights_cp(x), initial_weights(), atol=1e-4)


def test_residual_model_is_symmetric_with_a_nonzero_correction():
    model = MlpEvalModel(torch.ones(len(FEATURES)), initial_weights())
    torch.nn.init.normal_(model.layer2.weight)
    x = torch.randn(8, len(FEATURES))
    assert model(x).abs().max() > 0 and not torch.allclose(model(x), model.linear_layer(x))  # de correctie doet iets
    assert torch.allclose(model(-x), -model(x), atol=1e-4)


def test_residual_model_learns_a_nonlinear_term_and_keeps_the_linear_line_fixed(tmp_path):
    ds, w_true = synthetic()
    targets = ds.targets + 60 * torch.tanh(ds.data[:, 1:2] - ds.data[:, 2:3])  # oneven, maar niet lineair
    ds = torch.utils.data.TensorDataset(ds.data, targets)  # de DataLoader leest ds.tensors, niet ds.targets
    ds.data, ds.targets = ds.tensors
    torch.manual_seed(0)
    model = MlpEvalModel(ds.data.std(0), w_true)
    before = model.linear_layer.weight.clone()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=1e-5)
    learner = EvalRegressionLearner(model, torch.nn.MSELoss(), optimizer, K=100.0, folder=tmp_path)
    start = learner.test(ds, torch.device("cpu"))["verlies"]
    loader = torch.utils.data.DataLoader(ds, 64, shuffle=True)
    learner.train(loader, loader, 100, torch.device("cpu"), patience=100, verbose=False)
    learner.load("leader")
    assert torch.equal(model.linear_layer.weight, before)  # vast
    assert learner.test(ds, torch.device("cpu"))["verlies"] < 0.8 * start


def test_correction_export_never_overwrites_and_loads_back(tmp_path):
    model = MlpEvalModel(torch.ones(len(FEATURES)), initial_weights())
    torch.nn.init.normal_(model.layer2.weight)
    first = save_correction(model, tmp_path, {"test": 1})
    second = save_correction(model, tmp_path, {"test": 2})
    assert (first.name, second.name) == ("mg_mlp_v1.json", "mg_mlp_v2.json")
    saved = json.loads(first.read_text(encoding="utf-8"))
    assert saved["meta"]["test"] == 1

    def evaluate(x):  # zoals de bot het later zonder torch kan: alleen gewone getallen uit de json
        def g(f):
            l1, l2 = saved["lagen"]
            h = [max(0.0, sum(w * v for w, v in zip(row, f)) + b) for row, b in zip(l1["gewicht"], l1["bias"])]
            return sum(w * v for w, v in zip(l2["gewicht"][0], h)) + l2["bias"][0]
        f = [v / s for v, s in zip(x, saved["scale"])]
        lineair = sum(saved["gewichten"][k] * v for k, v in zip(saved["kenmerken"], x))
        return lineair + (g(f) - g([-v for v in f])) / 2
    x = torch.randn(4, len(FEATURES))
    assert all(abs(evaluate(row.tolist()) - float(model(row[None]).detach())) < 1e-3 for row in x)


def test_training_script_mlp_runs_end_to_end(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts" / "training"))
    from train_middenspel import main  # noqa: E402
    g = torch.Generator().manual_seed(0)
    rows = [{**dict(zip(FEATURES, torch.randn(len(FEATURES), generator=g).tolist())), "cp_wit": 20 * (i % 7 - 3),
             "deel": "val" if i % 5 == 0 else "train"} for i in range(100)]
    write_csv(tmp_path / "klaar.csv", rows)
    lineair = save_weights_json(initial_weights(), tmp_path / "fiveaichess/gewichten", {})
    set_active_mg_weights(lineair)  # --actief zet de correctie naast de actieve gewichten
    monkeypatch.chdir(tmp_path)  # export en checkpoints komen in tmp_path
    r = main(["--data", str(tmp_path / "klaar.csv"), "--model", "mlp", "--lineair", str(lineair), "--epochs", "3", "--stil",
              "--export", "--actief"])
    assert r["epochs"] >= 1 and (tmp_path / "fiveaichess/gewichten/mg_mlp_v1.json").is_file()
    assert [round(v, 2) for v in r["gewichten"].values()] == [round(w, 2) for w in load_weights_json(lineair).tolist()]
    pointer = json.loads((tmp_path / "fiveaichess/gewichten/actief.json").read_text())
    assert pointer == {"lineair": lineair.name, "mlp": "mg_mlp_v1.json"}


def _script(tmp_path, monkeypatch, n=100):
    sys.path.insert(0, str(ROOT / "scripts" / "training"))
    from train_middenspel import main
    g = torch.Generator().manual_seed(0)
    rows = [{**dict(zip(FEATURES, torch.randn(len(FEATURES), generator=g).tolist())), "cp_wit": 20 * (i % 7 - 3),
             "deel": "val" if i % 5 == 0 else "train"} for i in range(n)]
    write_csv(tmp_path / "klaar.csv", rows)
    monkeypatch.chdir(tmp_path)
    return lambda *a: main(["--data", str(tmp_path / "klaar.csv"), "--epochs", "3", "--stil", *a])


def test_a_second_run_continues_on_the_first_runs_parameters(tmp_path, monkeypatch, capsys):
    run = _script(tmp_path, monkeypatch)
    run("--model", "mlp", "--export")
    first = json.loads((tmp_path / "fiveaichess/gewichten/mg_mlp_v1.json").read_text())
    capsys.readouterr()
    run("--model", "mlp", "--export")
    out = capsys.readouterr().out
    second = json.loads((tmp_path / "fiveaichess/gewichten/mg_mlp_v2.json").read_text())
    assert "verder op mg_mlp_v1.json" in out and second["vorige"] == "mg_mlp_v1.json"
    assert second["lagen"][1]["gewicht"] != first["lagen"][1]["gewicht"]  # de tweede run is dus echt verder getraind
    run("--model", "mlp", "--opnieuw")
    assert "eerste run" in capsys.readouterr().out


def test_a_mlp_of_another_shape_or_line_is_not_continued(tmp_path, monkeypatch, capsys):
    run = _script(tmp_path, monkeypatch)
    run("--model", "mlp", "--export")
    capsys.readouterr()
    run("--model", "mlp", "--hidden", "8")
    assert "past niet" in capsys.readouterr().out
    run("--model", "lineair", "--export")  # nieuwe lineaire lijn: de mlp hoort daar niet meer bij
    capsys.readouterr()
    run("--model", "mlp")
    assert "past niet" in capsys.readouterr().out


def test_first_linear_run_starts_on_the_config_and_next_continues(tmp_path, monkeypatch, capsys):
    run = _script(tmp_path, monkeypatch)
    run("--export")
    assert "start op de config (v0)" in capsys.readouterr().out
    run("--export")
    assert "start op mg_lineair_v1.json" in capsys.readouterr().out
    assert json.loads((tmp_path / "fiveaichess/gewichten/mg_lineair_v2.json").read_text())["vorige"] == "mg_lineair_v1.json"


def test_run_is_logged_and_all_layers_are_frozen_after_export(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts" / "training"))
    from train_middenspel import main
    run = _script(tmp_path, monkeypatch)
    main(["--data", str(tmp_path / "klaar.csv"), "--epochs", "2", "--model", "mlp", "--export"])  # zonder --stil: met logboek
    rows = (tmp_path / "reports/middenspel_modellen.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2 and "mg_mlp_v1.json" in rows[1]
    model = MlpEvalModel(torch.ones(len(FEATURES)), initial_weights())
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert {r["laag"] for r in layer_changes(model, before)} == {"layer1", "layer2"}  # linear_layer is vast: telt niet mee
    model.freeze_all()
    assert not any(p.requires_grad for p in model.parameters()) and not model.training


# --- cnn: bord + kenmerken, uitvoer cp en diepte

def random_boards(n, seed=0):
    import random
    rng, boards = random.Random(seed), []
    for i in range(n):
        board = chess.Board()
        for _ in range(6 + i % 20):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        boards.append(board)
    return boards


def board_batch(boards):
    boards_t = torch.stack([encode_board(b) for b in boards]).float()
    mirrored = torch.stack([encode_board(b.mirror()) for b in boards]).float()
    return boards_t, torch.tensor([features_of(b.fen()) for b in boards], dtype=torch.float32), mirrored


def test_encode_board_start_position_and_mirror():
    planes = encode_board(chess.Board())
    assert planes.shape == (17, 8, 8) and planes[0, 1].sum() == 8 and planes[6, 6].sum() == 8  # pionnen op rij 2 en 7
    assert planes[12].min() == 1 and planes[13:17].min() == 1  # wit aan zet, vier rokaderechten
    mirrored = encode_board(chess.Board().mirror())
    assert torch.equal(mirrored[0:6], planes[6:12].flip(1)) and torch.equal(mirrored[6:12], planes[0:6].flip(1))  # kleuren gewisseld, bord omgedraaid
    assert torch.equal(mirrored[13], planes[15]) and torch.equal(mirrored[14], planes[16])  # rokaderechten wit en zwart gewisseld
    after_e4 = chess.Board(); after_e4.push_san("e4")
    assert encode_board(after_e4)[12].max() == 0  # zwart aan zet: vlak 12 overal 0


def test_cnn_starts_equal_to_linear_with_depth_25():
    boards = random_boards(6)
    b, f, m = board_batch(boards)
    cnn = CnnEvalModel(torch.ones(len(FEATURES)), initial_weights(), channels=4, hidden=8).eval()
    out = cnn(b, f, m)
    assert out.shape == (6, 2)
    assert torch.allclose(out[:, 0:1], LinearEvalModel(torch.ones(len(FEATURES)), initial_weights())(f), atol=1e-4)
    assert torch.allclose(out[:, 1], torch.full((6,), 25.0))


def test_cnn_cp_is_odd_and_depth_is_even_under_mirroring_and_bounded():
    b, f, m = board_batch(random_boards(8, seed=2))
    cnn = CnnEvalModel(torch.ones(len(FEATURES)), initial_weights(), channels=4, hidden=8)
    for layer in (cnn.layer_cp, cnn.layer_diepte):
        torch.nn.init.normal_(layer.weight, std=1.0)
        torch.nn.init.normal_(layer.bias, std=1.0)
    cnn.eval()
    out, mirrored_out = cnn(b, f, m), cnn(m, -f, b)
    assert torch.allclose(out[:, 0], -mirrored_out[:, 0], atol=1e-3)   # cp is oneven
    assert torch.allclose(out[:, 1], mirrored_out[:, 1], atol=1e-3)    # diepte is even
    assert (out[:, 1] >= 0).all() and (out[:, 1] <= 50).all()


def test_loss_with_two_outputs_ignores_missing_depth_labels():
    learner = EvalRegressionLearner(torch.nn.Identity(), torch.nn.MSELoss(), None, depth_lambda=1.0)
    pred = torch.tensor([[100.0, 30.0], [50.0, 10.0]])
    only_cp = learner._loss(pred, torch.tensor([[100.0, float("nan")], [50.0, float("nan")]]))
    with_depth = learner._loss(pred, torch.tensor([[100.0, 20.0], [50.0, float("nan")]]))
    assert only_cp == pytest.approx(0.0, abs=1e-7) and with_depth > only_cp  # alleen de bekende diepte telt


def board_csv(path, n=60):
    boards = random_boards(n, seed=5)
    rows = [{**dict(zip(FEATURES, features_of(b.fen()))), "fen": b.fen(), "cp_wit": 15 * (i % 9 - 4), "diepte": 20 + i % 45,
             "deel": "val" if i % 5 == 0 else "train"} for i, b in enumerate(boards)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["fen", "diepte"] + list(FEATURES) + ["cp_wit", "deel"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def test_board_dataset_shapes_and_depth_labels(tmp_path):
    rows = board_csv(tmp_path / "klaar.csv")
    labels = tmp_path / "diepte.csv"
    labels.write_text(f"fen,diepte_nodig,diepte_ref,niet_stabiel\n{rows[1]['fen']},21,30,0\n{rows[2]['fen']},77,30,1\n", encoding="utf-8")
    ds = MiddlegameBoardDataset(tmp_path / "klaar.csv", "train", labels)
    (board, features, mirrored), target = ds[0]
    assert board.shape == mirrored.shape == (17, 8, 8) and features.shape == (23,) and target.shape == (2,)
    assert ds.targets[0, 1] == 21 and ds.targets[1, 1] == 50 and torch.isnan(ds.targets[2, 1])  # label begrensd op 50
    own = MiddlegameBoardDataset(tmp_path / "klaar.csv", "train")  # standaard: de kolom diepte uit het csv-bestand zelf
    assert own.targets[:, 1].min() >= 20 and own.targets[:, 1].max() == 50 and not torch.isnan(own.targets).any()  # 20 + i % 45 loopt tot 64: begrensd


def test_training_script_cnn_runs_continues_and_exports_with_state(tmp_path, monkeypatch, capsys):
    sys.path.insert(0, str(ROOT / "scripts" / "training"))
    from train_middenspel import main
    rows = board_csv(tmp_path / "klaar.csv")
    monkeypatch.chdir(tmp_path)
    args = ["--data", str(tmp_path / "klaar.csv"), "--model", "cnn", "--channels", "4", "--hidden", "8", "--epochs", "2", "--stil", "--export"]
    line = save_weights_json(initial_weights(), tmp_path / "fiveaichess/gewichten", {})
    set_active_mg_weights(line)  # --actief zet het cnn naast de actieve gewichten
    r = main(args)
    assert "diepte_mae" in r["resultaat"]["val"] and r["epochs"] >= 1
    saved = json.loads((tmp_path / "fiveaichess/gewichten/mg_cnn_v1.json").read_text())
    assert saved["model"] == "cnn" and saved["uitvoer"] == ["cp", "diepte"] and "trainstaat" in saved
    assert [l["naam"] for l in saved["lagen"]] == ["conv1", "conv2", "conv3", "conv4", "layer1", "layer_cp", "layer_diepte"]
    capsys.readouterr()
    main(args)
    assert "verder op mg_cnn_v1.json" in capsys.readouterr().out
    main([*args, "--actief"])
    assert json.loads((tmp_path / "fiveaichess/gewichten/actief.json").read_text())["cnn"] == "mg_cnn_v3.json"
    assert saved["meta"]["diepte_mediaan"] > 0


def test_cnn_export_leaves_the_model_as_it_was(tmp_path):
    cnn = CnnEvalModel(torch.ones(len(FEATURES)), initial_weights(), channels=4, hidden=8)
    cnn.train()
    save_cnn(cnn, tmp_path, {})
    assert cnn.training and all(p.requires_grad for n, p in cnn.named_parameters() if not n.startswith("linear_layer"))


def test_bot_reproduces_the_trained_cnn_after_batchnorm_is_fused(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    cnn = CnnEvalModel(torch.ones(len(FEATURES)), initial_weights(), channels=4, hidden=8)
    torch.manual_seed(3)
    for m in cnn.modules():  # BatchNorm met eigen gemiddelden, gewichten en bias, zodat het verrekenen echt iets doet
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.normal_(), m.running_var.uniform_(0.5, 2.0), torch.nn.init.normal_(m.weight, 1.0, 0.3), torch.nn.init.normal_(m.bias, 0.0, 0.3)
    for layer in (cnn.layer_cp, cnn.layer_diepte):
        torch.nn.init.normal_(layer.weight, std=0.5)
        torch.nn.init.normal_(layer.bias, std=0.5)
    cnn.freeze_all()
    path = save_cnn(cnn, tmp_path, {"diepte_mediaan": 25.0})
    monkeypatch.setattr(cfg, "MG_CNN", None)
    monkeypatch.setattr(cfg, "MG_CNN_FILE", None)
    cfg.load_mg_cnn(path)
    boards = random_boards(5, seed=9)
    expected = cnn(*board_batch(boards))[:, 1]
    got = [cfg.MG_CNN.predict_depth(b) for b in boards]
    assert all(abs(g - float(e)) < 1e-2 for g, e in zip(got, expected))


def test_bot_does_not_import_torch():
    code = ("import sys; import fiveaichess.agents.chess_agent, fiveaichess.utilities.endgame_utility, "
            "fiveaichess.trainingsdata.training_data; assert 'torch' not in sys.modules")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


def test_board_dataset_is_cached_next_to_the_csv(tmp_path):
    board_csv(tmp_path / "klaar.csv")
    first = MiddlegameBoardDataset(tmp_path / "klaar.csv", "train")
    assert (tmp_path / "klaar.train.pt").is_file()
    again = MiddlegameBoardDataset(tmp_path / "klaar.csv", "train")  # nu uit de cache
    assert all(torch.equal(a, b) for a, b in zip(first.data, again.data)) and torch.equal(first.targets, again.targets)


def test_batches_give_every_row_once_as_float(tmp_path):
    from fiveaichess.nn.learners import Batches
    board_csv(tmp_path / "klaar.csv")
    ds = MiddlegameBoardDataset(tmp_path / "klaar.csv", "train")
    torch.manual_seed(0)
    batches = list(Batches(ds, 7, shuffle=True))
    assert len(batches) == len(Batches(ds, 7)) == -(-len(ds) // 7)
    (board, features, mirrored), _ = batches[0]
    assert board.dtype == mirrored.dtype == torch.float32 and board.shape[1:] == (17, 8, 8) and features.shape[1] == 23
    seen = torch.cat([t[:, 0] for _, t in batches])
    assert torch.equal(seen.sort().values, ds.targets[:, 0].sort().values)
