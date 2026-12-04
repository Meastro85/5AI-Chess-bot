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
from fiveaichess.heuristics.middlegame import evaluate_middlegame  # noqa: E402
from fiveaichess.nn.data import FEATURES, MiddlegameDataset, initial_weights  # noqa: E402
from fiveaichess.nn.learners import EvalRegressionLearner  # noqa: E402
from fiveaichess.nn.models import LinearEvalModel, save_weights_json  # noqa: E402
from fiveaichess.dataset import _mg_vector  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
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


def test_linear_model_starts_at_the_current_evaluation():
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
    assert (first.name, second.name) == ("mg_weights_v1.json", "mg_weights_v2.json")
    assert json.loads(first.read_text(encoding="utf-8"))["meta"]["test"] == 1
    for name in ("MG_WEIGHTS", "MG_TEMPO", "MG_WEIGHTS_FILE"):
        monkeypatch.setattr(cfg, name, getattr(cfg, name))
    cfg.load_mg_weights(second)
    assert cfg.MG_TEMPO == 2 * 10 and cfg.MG_WEIGHTS["bishop_pair"] == 60
    assert evaluate_middlegame(chess.Board()) == pytest.approx(20)


def test_bot_does_not_import_torch():
    code = ("import sys; import fiveaichess.agents.chess_agent, fiveaichess.utilities.endgame_utility, "
            "fiveaichess.training_data; assert 'torch' not in sys.modules")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0
