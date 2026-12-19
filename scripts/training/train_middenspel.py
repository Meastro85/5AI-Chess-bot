"""Ticket 13: de middenspel-modellen trainen uit middenspel_klaar.csv (ticket 12b): lineair, mlp en cnn.

Zelfde opbouw als run_linear_regression.py uit het deep learning-lab. Voorbeeld (vanuit 5AI-Chess-bot):
    python scripts\\training\\train_middenspel.py --model lineair
    python scripts\\training\\train_middenspel.py --model mlp --finale-test --export

Startpunt van een run: bestaat er al een mg_<model>_v<n>.json, dan gaat de training verder met de hoogste versie
(--opnieuw: toch vanaf de config). Anders start het lineaire model op de beginwaarden in config.py; het mlp start
met een correctie van 0 op de lineaire lijn (--lineair PAD of de hoogste mg_lineair_v<n>.json, anders de config).
Elke run toont de scores van vorige tegen nieuw, per kenmerk oud/nieuw, en per laag hoeveel er veranderd is.

--export zet het resultaat vast in fiveaichess/gewichten/mg_<model>_v<n>.json (alle lagen vast, nooit overschreven);
--export --actief laat de bot het voortaan standaard gebruiken (fiveaichess/gewichten/actief.json), ook in En Croissant.
Nodig: pip install torch (en matplotlib voor --plot)
"""
import argparse
import copy
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fiveaichess.heuristics.config import (set_active_mg_cnn, set_active_mg_correction,  # noqa: E402
                                          set_active_mg_weights)
from fiveaichess.heuristics.gewichten_json import latest, read_model  # noqa: E402
from fiveaichess.nn.data import FEATURES, MiddlegameBoardDataset, MiddlegameDataset, config_weights  # noqa: E402
from fiveaichess.nn.learners import Batches, EvalRegressionLearner  # noqa: E402
from fiveaichess.nn.models import (CnnEvalModel, LinearEvalModel, MlpEvalModel, layer_changes,  # noqa: E402
                                   load_weights_json, save_cnn, save_correction, save_weights_json)

GEWICHTEN = Path("fiveaichess/gewichten")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/dataset/middenspel_klaar.csv")
    p.add_argument("--model", choices=["lineair", "mlp", "cnn"], default="lineair",
                   help="lineair: de gewichten leren; mlp: een MLP als correctie bovenop vaste gewichten; "
                        "cnn: een cnn op het bord als correctie, met ook de diepte als uitvoer")
    p.add_argument("--opnieuw", action="store_true", help="niet verder trainen op de vorige versie, maar vanaf de config")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="auto", help="auto (GPU als die er is, anders CPU), cpu of cuda")
    p.add_argument("--epochs", type=int, default=200, help="maximum; early stopping stopt meestal eerder")
    p.add_argument("--patience", type=int, default=10, help="epochs zonder beter validatieverlies voor early stopping")
    p.add_argument("--lineair", default=None, metavar="PAD",
                   help="een mg_lineair_v<n>.json als startpunt (mlp: de vaste lineaire lijn); standaard de hoogste versie, anders de config")
    p.add_argument("--hidden", type=int, default=32, help="mlp: aantal neuronen in de verborgen laag")
    p.add_argument("--channels", type=int, default=16, help="cnn: aantal kanalen in de convoluties")
    p.add_argument("--depth-lambda", type=float, default=0.1, help="cnn: gewicht van de diepte in het verlies")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="mlp en cnn: weight decay (AdamW)")
    p.add_argument("--lr", type=float, default=None, help="learning rate (lineair: 1e-2 met Adam, mlp: 1e-3 met AdamW)")
    p.add_argument("--anker", type=float, default=1e-7,
                   help="sterkte van het L2-anker naar het startpunt (het verlies is klein: 1e-6 houdt de gewichten al bijna vast)")
    p.add_argument("--vast", nargs="*", default=["material"], metavar="KENMERK",
                   help="kenmerken die niet meeleren (standaard material: zo blijft de schaal in cp gelijk)")
    p.add_argument("--K", type=float, default=400.0, help="schaal van cp naar winstkans: sigmoid(cp / K)")
    p.add_argument("--finale-test", action="store_true", help="ook de testset meten (alleen voor de finale versie)")
    p.add_argument("--export", action="store_true", help="vastzetten in fiveaichess/gewichten/mg_<model>_v<n>.json")
    p.add_argument("--actief", action="store_true", help="met --export: zet dit als standaard (fiveaichess/gewichten/actief.json)")
    p.add_argument("--csv", default="reports/middenspel_modellen.csv", help="logboek: één rij per run (niet met --stil)")
    p.add_argument("--plot", action="store_true", help="verliescurves tonen (matplotlib)")
    p.add_argument("--stil", action="store_true", help="geen uitvoer per epoch (voor optimaliseer_middenspel.py)")
    args = p.parse_args(argv)
    if args.actief and not args.export:
        p.error("--actief werkt alleen samen met --export")
    if args.lr is None:
        args.lr = 1e-2 if args.model == "lineair" else 1e-3
    return args


def show(name, r):
    depth = f"   diepte afwijking {r['diepte_mae']:.1f} plies" if "diepte_mae" in r else ""
    print(f"  {name:<24} verlies {r['verlies']:.5f}   RMSE {r['rmse_cp']:6.1f} cp   correlatie {r['correlatie']:.3f}{depth}")


def show_change(name, old, new):
    pct = 100 * (new["verlies"] - old["verlies"]) / old["verlies"]
    print(f"  {name:<8} verlies {old['verlies']:.5f} -> {new['verlies']:.5f} ({pct:+.1f}%)   "
          f"RMSE {old['rmse_cp']:.1f} -> {new['rmse_cp']:.1f} cp   correlatie {old['correlatie']:.3f} -> {new['correlatie']:.3f}"
          + (f"   diepte afwijking {old['diepte_mae']:.1f} -> {new['diepte_mae']:.1f} plies" if "diepte_mae" in new and "diepte_mae" in old else ""))


def start_point(args):
    """(lineaire lijn in cp, vorige versie of None, uitleg). Een run begint nooit stil ergens anders dan hier staat."""
    folder = GEWICHTEN
    explicit = Path(args.lineair) if args.lineair else None
    line_file = explicit or (None if args.opnieuw else latest(folder, "lineair"))
    line = load_weights_json(line_file) if line_file else config_weights()
    line_name = line_file.name if line_file else "de config (v0)"
    if args.model == "lineair":
        return line, (line_file.name if line_file else None), f"lineair: start op {line_name}"
    prev = None if args.opnieuw else latest(folder, args.model)
    if prev is None:
        return line, None, f"{args.model}: eerste run, correctie 0 op de lineaire lijn van {line_name}"
    data = read_model(prev)
    layer1 = next(l for l in data["lagen"] if l["naam"] == "layer1")
    have, want = ((layer1["uit"],), (args.hidden,)) if args.model == "mlp" else ((data["lagen"][0]["uit"], layer1["uit"]), (args.channels, args.hidden))
    same_line = all(abs(data["gewichten"][k] - v) <= 0.01 for k, v in zip(FEATURES, line.tolist()))
    if have != want or not same_line:
        why = f"vorm {have} tegen {want}" if have != want else f"de lineaire lijn is anders dan {line_name}"
        return line, None, f"{args.model}: {prev.name} past niet ({why}); start met correctie 0 op {line_name}"
    return line, prev.name, f"{args.model}: verder op {prev.name} (lineaire lijn: {line_name})"


def main(argv=None) -> dict:
    """Train, test en (met --export) zet het model vast. Geeft de resultaten en de gewichten in cp terug."""
    args = parse_args(argv)

    ## INITIALISATION
    torch.manual_seed(args.seed)

    ## HARDWARE ACCELERATION
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    print(f"rekenen op: {device}")

    ## DATA
    Dataset = MiddlegameBoardDataset if args.model == "cnn" else MiddlegameDataset
    train_dataset = Dataset(args.data, "train")
    valid_dataset = Dataset(args.data, "val")
    print(f"train: {len(train_dataset)} stellingen, val: {len(valid_dataset)}")
    features = train_dataset.data[1] if args.model == "cnn" else train_dataset.data
    scale = features.std(dim=0)
    scale[scale == 0] = 1.0  # een kenmerk dat nooit verandert, niet delen door 0
    train_dataloader = Batches(train_dataset, args.batch_size, shuffle=True)
    valid_dataloader = Batches(valid_dataset, 4096)

    ## MODEL DEFINITION
    w_line, vorige, uitleg = start_point(args)
    print(uitleg)
    criterion = torch.nn.MSELoss()
    if args.model in ("mlp", "cnn"):  # weight decay trekt de correctie naar 0 (= geen correctie); de lineaire lijn staat vast
        model = (MlpEvalModel(scale, w_line, hidden=args.hidden) if args.model == "mlp"
                 else CnnEvalModel(scale, w_line, channels=args.channels, hidden=args.hidden))
        if vorige:
            model.load_layers(read_model(GEWICHTEN / vorige))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                                      weight_decay=args.weight_decay)
        learner = EvalRegressionLearner(model, criterion, optimizer, K=args.K, depth_lambda=args.depth_lambda)
    else:
        model = LinearEvalModel(scale, w_line)
        unknown = set(args.vast) - set(FEATURES)
        if unknown:
            sys.exit(f"--vast: onbekende kenmerken {sorted(unknown)}")
        model.freeze(args.vast)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)  # lineair: geen weight decay, wel het anker
        learner = EvalRegressionLearner(model, criterion, optimizer, K=args.K, anchor_lambda=args.anker,
                                        w0=model.linear_layer.weight)
    start_model = copy.deepcopy(model)  # het model bij de start: "vorige" in alle vergelijkingen
    before = {k: v.clone() for k, v in model.state_dict().items()}
    w_before = model.effective_weights_cp(valid_dataset.data)

    print("\nVorige: het model bij de start van deze run (niet getraind):")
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
    print(f"Resultaat ({args.model}, leader), vorige tegen nieuw:")
    result = {"train": learner.test(train_dataset, device), "val": learner.test(valid_dataset, device)}
    if args.finale_test:
        test_dataset = Dataset(args.data, "test")
        result["test"] = learner.test(test_dataset, device)
        a0["test"] = EvalRegressionLearner(start_model, criterion, None, K=args.K).test(test_dataset, device)
    for part, r in result.items():
        show_change(part, a0[part], r)
    model.to("cpu")  # de tabellen en de export rekenen met de cpu-tensors van de data

    w_new = model.weights_cp()
    w_shown = model.effective_weights_cp(valid_dataset.data)
    if args.model != "lineair":
        print(f"\n{args.model}: 'oud' en 'nieuw' = gemiddelde helling van lineair + correctie op de val-stellingen (het lineaire deel zelf is vast)")
    print(f"\n{'kenmerk':<20}{'oud':>10}{'nieuw':>10}{'verschil':>10}")
    for name, old, new in zip(FEATURES, w_before.tolist(), w_shown.tolist()):
        flag = "  <- teken gewisseld" if old * new < 0 else ""
        print(f"{name:<20}{old:>10.2f}{new:>10.2f}{new - old:>+10.2f}{flag}")

    print(f"\n{'laag':<14}{'deel':<8}{'norm voor':>12}{'norm na':>12}{'verandering':>13}")
    for row in layer_changes(model, before):
        for part in [k for k in row if k != "laag"]:
            old, new, diff = row[part]
            rel = f"{100 * diff / old:>11.1f}%" if old > 1e-9 else f"{'(start 0)':>12}"
            print(f"{row['laag']:<14}{part:<8}{old:>12.4f}{new:>12.4f}{rel:>13}")

    ## EXPORT (alle lagen vast en vastzetten)
    model.freeze_all()
    saved = None
    hyper = {k: getattr(args, k) for k in ("seed", "batch_size", "lr", "anker", "vast", "K", "patience", "model", "opnieuw",
                                           "lineair", "hidden", "weight_decay", "channels", "depth_lambda")}
    if args.export:
        meta = {"model": type(model).__name__, "data": args.data,
                "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest()[:16],
                "train_stellingen": len(train_dataset), "epochs_gedraaid": len(train_losses),
                "hyperparameters": hyper, "a0": a0, "resultaat": {**result, "vorige_val": a0["val"]}}
        if args.model == "cnn":  # de bot deelt de geschatte diepte hierdoor: complexiteit 1 = een gewone stelling
            depths = train_dataset.targets[:, 1]
            meta["diepte_mediaan"] = None if torch.isnan(depths).all() else float(depths[~torch.isnan(depths)].median())
        saver = {"mlp": save_correction, "cnn": save_cnn}.get(args.model, save_weights_json)
        saved = saver(w_new if args.model == "lineair" else model, GEWICHTEN, meta, vorige)
        print(f"\nVastgezet in {saved}")
        if args.actief:
            {"mlp": set_active_mg_correction, "cnn": set_active_mg_cnn}.get(args.model, set_active_mg_weights)(saved)
            print("actief.json bijgewerkt: de bot gebruikt dit voortaan standaard"
                  + (" (een eerder gekoppeld mlp is losgekoppeld: het hoorde bij de oude lineaire lijn)" if args.model == "lineair" else ""))
    elif not args.stil:
        print("\nNIET vastgezet (het gaat verloren, en de volgende run begint weer bij het vorige punt): gebruik --export, en --actief om het standaard te laten gebruiken.")
    if not args.stil:
        log_run(args.csv, args, saved, vorige, a0, result, hyper)
    return {"a0": a0, "resultaat": result, "gewichten": dict(zip(FEATURES, w_new.tolist())),
            "epochs": len(train_losses)}


def log_run(path, args, saved, vorige, a0, result, hyper):
    """Eén rij per run in het logboek, zodat de modellen op dezelfde validatieset naast elkaar liggen."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"datum": datetime.now().isoformat(timespec="seconds"), "model": args.model, "bestand": saved.name if saved else "",
           "vorige": vorige or "", "val_verlies_voor": f"{a0['val']['verlies']:.6f}", "val_verlies_na": f"{result['val']['verlies']:.6f}",
           "val_rmse_cp": f"{result['val']['rmse_cp']:.1f}", "val_correlatie": f"{result['val']['correlatie']:.3f}",
           "test_verlies": f"{result['test']['verlies']:.6f}" if "test" in result else "", "hyperparameters": json.dumps(hyper)}
    new = not path.is_file()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
