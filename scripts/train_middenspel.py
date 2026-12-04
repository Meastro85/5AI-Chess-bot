"""Ticket 13, fase 1: de middenspelgewichten (MG_WEIGHTS + MG_TEMPO) leren uit middenspel_klaar.csv (ticket 12b).

Zelfde opbouw als run_linear_regression.py uit het deep learning-lab. Voorbeeld (vanuit 5AI-Chess-bot-main):
    python scripts\\train_middenspel.py
    python scripts\\train_middenspel.py --finale-test --export

Met --export komen de gewichten vast in data/gewichten/mg_weights_v<n>.json; de bot gebruikt ze met
    python scripts\\play_match.py ... --mg-gewichten data\\gewichten\\mg_weights_v1.json
Met --export --actief gebruikt de bot ze voortaan standaard (data/gewichten/actief.json), ook in En Croissant.
Nodig: pip install torch (en matplotlib voor --plot)
"""
import argparse
import hashlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fiveaichess.heuristics.config import set_active_mg_weights  # noqa: E402
from fiveaichess.nn.data import FEATURES, MiddlegameDataset, initial_weights  # noqa: E402
from fiveaichess.nn.learners import EvalRegressionLearner  # noqa: E402
from fiveaichess.nn.models import LinearEvalModel, save_weights_json  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/dataset/middenspel_klaar.csv")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=200, help="maximum; early stopping stopt meestal eerder")
    p.add_argument("--patience", type=int, default=10, help="epochs zonder beter validatieverlies voor early stopping")
    p.add_argument("--lr", type=float, default=1e-2, help="learning rate (Adam)")
    p.add_argument("--anker", type=float, default=1e-7,
                   help="sterkte van het L2-anker naar de huidige gewichten (het verlies is klein: 1e-6 houdt ze al bijna vast)")
    p.add_argument("--vast", nargs="*", default=["material"], metavar="KENMERK",
                   help="kenmerken die niet meeleren (standaard material: zo blijft de schaal in cp gelijk)")
    p.add_argument("--K", type=float, default=400.0, help="schaal van cp naar winstkans: sigmoid(cp / K)")
    p.add_argument("--finale-test", action="store_true", help="ook de testset meten (alleen voor de finale versie)")
    p.add_argument("--export", action="store_true", help="gewichten vastzetten in data/gewichten/mg_weights_v<n>.json")
    p.add_argument("--actief", action="store_true", help="met --export: zet deze gewichten als standaard (data/gewichten/actief.json)")
    p.add_argument("--plot", action="store_true", help="verliescurves tonen (matplotlib)")
    p.add_argument("--stil", action="store_true", help="geen uitvoer per epoch (voor optimaliseer_middenspel.py)")
    args = p.parse_args(argv)
    if args.actief and not args.export:
        p.error("--actief werkt alleen samen met --export")
    return args


def show(name, r):
    print(f"  {name:<24} verlies {r['verlies']:.5f}   RMSE {r['rmse_cp']:6.1f} cp   correlatie {r['correlatie']:.3f}")


def main(argv=None) -> dict:
    """Train, test en (met --export) zet de gewichten vast. Geeft de resultaten en de gewichten in cp terug."""
    args = parse_args(argv)

    ## INITIALISATION
    torch.manual_seed(args.seed)

    ## HARDWARE ACCELERATION (23 invoerwaarden: de CPU volstaat)
    device = torch.device("cpu")

    ## DATA
    train_dataset = MiddlegameDataset(args.data, "train")
    valid_dataset = MiddlegameDataset(args.data, "val")
    print(f"train: {len(train_dataset)} stellingen, val: {len(valid_dataset)}")
    scale = train_dataset.data.std(dim=0)
    scale[scale == 0] = 1.0  # een kenmerk dat nooit verandert, niet delen door 0
    train_dataloader = torch.utils.data.DataLoader(train_dataset, args.batch_size, shuffle=True)
    valid_dataloader = torch.utils.data.DataLoader(valid_dataset, 1024)

    ## MODEL DEFINITION
    w_start = initial_weights()
    model = LinearEvalModel(scale, w_start)
    unknown = set(args.vast) - set(FEATURES)
    if unknown:
        sys.exit(f"--vast: onbekende kenmerken {sorted(unknown)}")
    model.freeze(args.vast)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)  # fase 1: geen weight decay, wel het anker
    learner = EvalRegressionLearner(model, criterion, optimizer, K=args.K, anchor_lambda=args.anker,
                                    w0=model.linear_layer.weight)

    print("\nA0, de huidige gewichten (niet getraind):")
    a0 = {"train": learner.test(train_dataset, device), "val": learner.test(valid_dataset, device)}
    for part, r in a0.items():
        show(part, r)
    print()

    ## TRAINING
    train_losses, valid_losses = learner.train(train_dataloader, valid_dataloader, args.epochs, device,
                                                 args.patience, verbose=not args.stil)
    if args.plot:
        import matplotlib.pyplot as plt
        plt.plot(range(1, len(train_losses) + 1), train_losses, label="Training loss")
        plt.plot(range(1, len(valid_losses) + 1), valid_losses, label="Validation loss")
        plt.xlabel("Epoch"), plt.ylabel("Loss (MSE in winstkans)"), plt.legend(), plt.show()

    print(f"{len(train_losses)} epochs gedraaid\n")

    ## TESTING
    learner.load("leader")  # de versie met het laagste validatieverlies
    print("Fase 1, geleerde gewichten (leader):")
    result = {"train": learner.test(train_dataset, device), "val": learner.test(valid_dataset, device)}
    if args.finale_test:
        test_dataset = MiddlegameDataset(args.data, "test")
        result["test"] = learner.test(test_dataset, device)
        a0["test"] = EvalRegressionLearner(LinearEvalModel(scale, w_start), criterion, None, K=args.K).test(
            test_dataset, device)
    for part, r in result.items():
        show(part, r)
    if "test" in a0:
        show("test (A0 ter vergelijking)", a0["test"])

    w_new = model.weights_cp()
    print(f"\n{'kenmerk':<20}{'oud':>10}{'nieuw':>10}{'verschil':>10}")
    for name, old, new in zip(FEATURES, w_start.tolist(), w_new.tolist()):
        flag = "  <- teken gewisseld" if old * new < 0 else ""
        print(f"{name:<20}{old:>10.2f}{new:>10.2f}{new - old:>+10.2f}{flag}")

    ## EXPORT (gewichten vastzetten)
    if args.export:
        meta = {"model": "LinearEvalModel", "data": args.data,
                "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest()[:16],
                "train_stellingen": len(train_dataset), "epochs_gedraaid": len(train_losses),
                "hyperparameters": {k: getattr(args, k) for k in ("seed", "batch_size", "lr", "anker", "vast", "K", "patience")},
                "a0": a0, "resultaat": result}
        saved = save_weights_json(w_new, 'data/gewichten', meta)
        print(f"\nGewichten vastgezet in {saved}")
        if args.actief:
            set_active_mg_weights(saved)
            print("actief.json bijgewerkt: de bot gebruikt deze gewichten voortaan standaard")
    elif not args.stil:
        print("\nGewichten NIET vastgezet (ze gaan verloren): gebruik --export, en --actief om ze standaard te laten gebruiken.")
    return {"a0": a0, "resultaat": result, "gewichten": dict(zip(FEATURES, w_new.tolist())),
            "epochs": len(train_losses)}


if __name__ == "__main__":
    main()
