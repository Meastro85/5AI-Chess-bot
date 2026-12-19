r"""Spec 10: het evaluatiemodel (heuristiek + NNUE) trainen uit nnue_klaar.csv.

Zelfde opbouw als de scripts uit het deep learning-lab. Voorbeeld (vanuit 5AI-Chess-bot):
    python scripts\training\train_nnue.py --stap lineair
    python scripts\training\train_nnue.py --stap nnue --export
    python scripts\training\train_nnue.py --stap nnue --export --finale-test

--stap lineair: alleen linear_mg en linear_eg, start op de gewichten die de bot nu gebruikt (MG_WEIGHTS en MG_TEMPO,
uit actief.json; EG_* uit config.py). Daarna bevroren en bewaard in checkpoints/nnue/NnueModel_lineair.
--stap nnue: de lineaire lijnen uit die checkpoint (bevroren) + de NNUE, koppen op nul bij de start. Daarna freeze(),
de vergelijking met mg_lineair_v2, mg_mlp_v1 en mg_cnn_v2 op dezelfde val-stellingen, en met --export
fiveaichess/gewichten/nnue_v<n>.json. --finale-test meet de testset (pas na --stap nnue, één keer).
De eerste run bewaart de data naast de csv (nnue_klaar.<deel>.pt); volgende runs laden die meteen.
Nodig: pip install torch numpy
"""
import argparse
import copy
import csv
import hashlib
import math
import sys
from pathlib import Path

import chess
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fiveaichess.heuristics import config as cfg  # noqa: E402
from fiveaichess.heuristics.endgame import eg_weights  # noqa: E402
from fiveaichess.heuristics.gewichten_json import read_model  # noqa: E402
from fiveaichess.nn.data import FEATURES, encode_board, open_nnue, val_middenspel  # noqa: E402
from fiveaichess.nn.learners import Batches, EvalRegressionLearner  # noqa: E402
from fiveaichess.nn.models import (CnnEvalModel, MlpEvalModel, NnueModel, load_weights_json,  # noqa: E402
                                   save_nnue)
from scripts.training.train_middenspel import show, show_change  # noqa: E402

CHECKPOINTS = "checkpoints/nnue"
GEWICHTEN = Path("fiveaichess/gewichten")
OLD_MODELS = ("mg_lineair_v2.json", "mg_mlp_v1.json", "mg_cnn_v2.json")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/dataset/nnue_klaar.csv",
                   help="een nnue_klaar.csv of een map van scripts\\data\\data_exporteer.py (memmap, voor de volledige dataset)")
    p.add_argument("--stap", choices=["lineair", "nnue"], required=True,
                   help="lineair: de heuristiek per fase; nnue: de NNUE op de bevroren heuristiek")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=None, help="standaard 1e-2 (lineair) of 1e-3 (nnue)")
    p.add_argument("--epochs", type=int, default=None, help="maximum, standaard 100 (lineair) of 60 (nnue); 0 = niet trainen, alleen de bewaarde leader meten en eventueel exporteren")
    p.add_argument("--patience", type=int, default=5, help="epochs zonder beter validatieverlies voor early stopping")
    p.add_argument("--lr-plateau", action="store_true",
                   help="leersnelheid / 10 na 2 epochs zonder beter validatieverlies (minimum 1e-5); standaard uit (spec: vast)")
    p.add_argument("--K", type=float, default=400.0, help="schaal van cp naar winstkans: sigmoid(cp / K)")
    p.add_argument("--device", default="auto", help="auto (GPU als die er is, anders CPU), cpu of cuda")
    p.add_argument("--vast", nargs="*", default=[], metavar="KENMERK",
                   help="lineair: kenmerken die niet meeleren, in beide fases (bv. material: een pion blijft 100 cp)")
    p.add_argument("--fractie", type=float, default=1.0,
                   help="train op een willekeurig deel (0 < f <= 1) van de trainrijen, voor een leercurve; val blijft volledig")
    p.add_argument("--vergelijk", action="store_true",
                   help="nnue: ook vergelijken met mg_lineair_v2, mg_mlp_v1 en mg_cnn_v2 op de val-stellingen met p = 0 "
                        "(duurt lang: alle oude modellen rekenen ~2 M stellingen door); standaard uit")
    p.add_argument("--export", action="store_true", help="nnue: vastzetten in fiveaichess/gewichten/nnue_v<n>.json")
    p.add_argument("--finale-test", action="store_true", help="nnue: ook de testset meten (één keer, op het einde)")
    args = p.parse_args(argv)
    if args.stap == "lineair" and (args.export or args.finale_test):
        p.error("--export en --finale-test horen bij --stap nnue")
    if args.vast and args.stap != "lineair":
        p.error("--vast hoort bij --stap lineair (in --stap nnue staan de lineaire lijnen al helemaal vast)")
    unknown = set(args.vast) - {n for mg, eg in cfg.NNUE_SETS.values() for n in mg + eg}
    if unknown:
        p.error(f"--vast: onbekende kenmerken {sorted(unknown)}")
    if not 0 < args.fractie <= 1:
        p.error("--fractie moet tussen 0 en 1 liggen")
    if args.fractie < 1 and (args.export or args.finale_test):
        p.error("--fractie is voor een leercurve: niet samen met --export of --finale-test")
    nnue = args.stap == "nnue"
    args.lr = args.lr or (1e-3 if nnue else 1e-2)
    if args.epochs is None:
        args.epochs = 60 if nnue else 100
    return args


def current_weights(mg_cols=None, eg_cols=None) -> tuple[torch.Tensor, torch.Tensor]:
    """De gewichten die de bot nu gebruikt, in de volgorde van de kolommen (standaard de goedkope set van spec 10)."""
    from fiveaichess.trainingsdata.training_data import NNUE_EG, NNUE_MG
    egw = {"mobility": cfg.EG_MOBILITY_FACTOR, **eg_weights()}  # mobility: alleen in de volledige set (spec 11)
    w_mg = [cfg.MG_TEMPO if c == "mg_tempo" else cfg.MG_WEIGHTS[c[3:]] for c in (mg_cols or NNUE_MG)]
    w_eg = [cfg.EG_TEMPO if c == "eg_tempo" else egw[c[3:]] for c in (eg_cols or NNUE_EG)]
    return torch.tensor(w_mg, dtype=torch.float32), torch.tensor(w_eg, dtype=torch.float32)


def metrics(pred: torch.Tensor, target: torch.Tensor, K: float) -> dict:
    """Dezelfde maten als EvalRegressionLearner.test, voor modellen buiten de learner."""
    loss = torch.mean((torch.sigmoid(pred / K) - torch.sigmoid(target / K)) ** 2).item()
    return {"verlies": loss, "rmse_cp": math.sqrt(torch.mean((pred - target) ** 2).item()),
            "correlatie": torch.corrcoef(torch.stack([pred, target]))[0, 1].item()}


@torch.no_grad()
def old_model_predictions(fens: list[str]) -> dict[str, torch.Tensor]:
    """cp vanuit de speler aan zet van de oude middenspelmodellen (23 kenmerken; het cnn ook met het bord)."""
    from fiveaichess.trainingsdata.dataset import _mg_vector
    boards = [chess.Board(f) for f in fens]
    sign = torch.tensor([1.0 if b.turn == chess.WHITE else -1.0 for b in boards])
    x = torch.tensor([[_mg_vector(b)[k] for k in FEATURES[:-1]] + [s] for b, s in zip(boards, sign.tolist())])
    out = {}
    for name in OLD_MODELS:
        path = GEWICHTEN / name
        if not path.is_file():
            print(f"  {name}: niet gevonden, overgeslagen")
            continue
        data, w = read_model(path), load_weights_json(path)
        if data["model"] == "lineair":
            white = x @ w
        elif data["model"] == "mlp":
            model = MlpEvalModel(torch.tensor(data["scale"]), w, hidden=data["lagen"][0]["uit"])
            model.load_layers(data)
            white = model.eval()(x)[:, 0]
        else:
            layer1 = next(l for l in data["lagen"] if l["naam"] == "layer1")
            model = CnnEvalModel(torch.tensor(data["scale"]), w, channels=data["lagen"][0]["uit"], hidden=layer1["uit"])
            model.load_layers(data)
            model.eval()
            white = torch.cat([model(torch.stack([encode_board(b) for b in boards[i:i + 2048]]).float(), x[i:i + 2048],
                                     torch.stack([encode_board(b.mirror()) for b in boards[i:i + 2048]]).float())[:, 0]
                               for i in range(0, len(boards), 2048)])
        out[name] = white * sign
    return out


def seen_positions(data_file: str) -> set[str] | None:
    """De stellingen (zonder zetnummers) uit train en val van de data waarop een oud model getraind is."""
    path = Path(data_file.replace("\\", "/"))
    if not path.is_file():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return {" ".join(r["fen"].split()[:4]) for r in csv.DictReader(f) if r["deel"] in ("train", "val")}


def compare_old(args, learner, valid_dataset, device) -> dict:
    """Op de val-stellingen met p = 0 (het terrein van de oude middenspelmodellen): nieuw tegenover elk oud model,
    telkens zonder de stellingen die dat oude model zelf in train of val had (anders is het voordeel oneerlijk)."""
    if Path(args.data).is_dir():
        rows = val_middenspel(args.data)
    else:
        with open(args.data, newline="", encoding="utf-8") as f:
            rows = [(r["fen"], float(r["cp_zet"])) for r in csv.DictReader(f) if r["deel"] == "val" and float(r["p"]) == 0.0]
    mask = valid_dataset.data[2][:, 0] == 0.0
    data, target = tuple(d[mask] for d in valid_dataset.data), valid_dataset.targets[mask]
    assert len(rows) == len(target), "val-rijen en dataset lopen niet gelijk"
    new = learner.model.to(device).eval()
    with torch.no_grad():
        pred_new = torch.cat([new(*[d[i:i + 4096].float().to(device) for d in data])[:, 0].cpu() for i in range(0, len(target), 4096)])
    print(f"\nVergelijking op de val-stellingen met p = 0 (middenspel), {len(rows)} in totaal:")
    results = {}
    for name, pred in old_model_predictions([fen for fen, _ in rows]).items():
        seen = seen_positions(read_model(GEWICHTEN / name)["meta"].get("data", ""))
        keep = torch.tensor([seen is None or " ".join(fen.split()[:4]) not in seen for fen, _ in rows])
        note = "trainingsdata niet gevonden, alles telt" if seen is None else f"{int(keep.sum())} stellingen die {name} nooit zag"
        old, ours = metrics(pred[keep], target[keep, 0], args.K), metrics(pred_new[keep], target[keep, 0], args.K)
        results[name] = {"oud": old, "nnue": ours, "stellingen": int(keep.sum())}
        print(f"  {name} ({note}):")
        show("    oud", old)
        show("    nnue", ours)
    return results


def main(argv=None) -> dict:
    args = parse_args(argv)
    nnue = args.stap == "nnue"

    ## INITIALISATION
    torch.manual_seed(args.seed)

    ## HARDWARE ACCELERATION
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    print(f"rekenen op: {device}")

    ## DATA
    train_dataset = open_nnue(args.data, "train")
    valid_dataset = open_nnue(args.data, "val")
    NNUE_MG, NNUE_EG = train_dataset.mg_names, train_dataset.eg_names  # de kenmerkset van deze data (spec 11)
    if args.fractie < 1 and hasattr(train_dataset, "head"):  # memmap: de rijen zijn al geschud, dus de eerste fractie volstaat
        train_dataset = train_dataset.head(max(1, round(args.fractie * len(train_dataset))))
    elif args.fractie < 1:  # een vaste willekeurige selectie (seed), zodat runs met dezelfde fractie vergelijkbaar zijn
        keep = torch.randperm(len(train_dataset), generator=torch.Generator().manual_seed(args.seed))
        keep = keep[:max(1, round(args.fractie * len(train_dataset)))]
        train_dataset.data, train_dataset.targets = tuple(d[keep] for d in train_dataset.data), train_dataset.targets[keep]
    print(f"train: {len(train_dataset)} stellingen" + (f" ({args.fractie:.0%})" if args.fractie < 1 else "")
          + f", val: {len(valid_dataset)}")
    train_dataloader = Batches(train_dataset, args.batch_size, shuffle=True)
    valid_dataloader = Batches(valid_dataset, args.batch_size)

    meting = train_dataset.head(1_000_000) if hasattr(train_dataset, "head") else train_dataset  # memmap: een steekproef volstaat

    ## MODEL DEFINITION
    if nnue:
        line = Path(CHECKPOINTS) / "NnueModel_lineair"
        if not line.is_file():
            sys.exit(f"{line} ontbreekt: draai eerst --stap lineair")
        model = NnueModel(torch.ones(len(NNUE_MG)), torch.ones(len(NNUE_EG)), torch.zeros(len(NNUE_MG)),
                          torch.zeros(len(NNUE_EG)), nnue=True)
        state = torch.load(line, weights_only=True)
        if (state["linear_mg.weight"].shape[1], state["linear_eg.weight"].shape[1]) != (len(NNUE_MG), len(NNUE_EG)):
            sys.exit(f"{line} hoort bij een andere kenmerkset dan {args.data}: draai eerst --stap lineair op deze data")
        model.load_state_dict({k: v for k, v in state.items() if k in ("scale_mg", "scale_eg", "linear_mg.weight", "linear_eg.weight")},
                              strict=False)  # alleen de lineaire lijnen van stap 1; de NNUE start nieuw
        model.freeze_linear()
        what = "Vorige: het model van --stap lineair (de koppen staan op nul):"
    else:
        scale_mg, scale_eg = (x.float().std(dim=0) for x in meting.data[:2])
        for scale in (scale_mg, scale_eg):
            scale[scale == 0] = 1.0  # een kolom die nooit verandert (tempo): niet delen door 0
        model = NnueModel(scale_mg, scale_eg, *current_weights(NNUE_MG, NNUE_EG))
        for layer, names in ((model.linear_mg, NNUE_MG), (model.linear_eg, NNUE_EG)):  # zoals LinearEvalModel.freeze
            mask = torch.tensor([[0.0 if n.split("_", 1)[1] in args.vast else 1.0 for n in names]])
            layer.weight.register_hook(lambda grad, mask=mask: grad * mask.to(grad.device))
        source = Path(cfg.MG_WEIGHTS_FILE).name if cfg.MG_WEIGHTS_FILE else "de config (v0)"
        what = f"Vorige: middenspel uit {source}, eindspel met de handmatige EG_*-gewichten (niet getraind):"
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)  # geen weight decay
    learner = EvalRegressionLearner(model, torch.nn.MSELoss(), optimizer, K=args.K, folder=CHECKPOINTS)
    start_model = copy.deepcopy(model)
    print(f"\n{what}")
    a0 = {"train": learner.test(meting, device), "val": learner.test(valid_dataset, device)}
    for part, r in a0.items():
        show(part, r)
    print()

    ## TRAINING
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=2, min_lr=1e-5)
                 if args.lr_plateau else None)
    train_losses, _ = learner.train(train_dataloader, valid_dataloader, args.epochs, device, args.patience,
                                    scheduler=scheduler)
    print(f"{len(train_losses)} epochs gedraaid\n")

    ## TESTING
    learner.load("leader")  # de versie met het laagste validatieverlies
    print(f"Resultaat ({args.stap}, leader), vorige tegen nieuw:")
    result = {"train": learner.test(meting, device), "val": learner.test(valid_dataset, device)}
    if args.finale_test:
        test_dataset = open_nnue(args.data, "test")
        result["test"] = learner.test(test_dataset, device)
        a0["test"] = EvalRegressionLearner(start_model, torch.nn.MSELoss(), None, K=args.K).test(test_dataset, device)
    for part, r in result.items():
        show_change(part, a0[part], r)

    if not nnue:
        model.to("cpu")
        print(f"\n{'kenmerk':<24}{'oud':>10}{'nieuw':>10}{'verschil':>10}")
        for names, old, new in zip((NNUE_MG, NNUE_EG), start_model.weights_cp(), model.weights_cp()):
            for name, o, n in zip(names, old.tolist(), new.tolist()):
                flag = "  <- teken gewisseld" if o * n < 0 else ""
                print(f"{name:<24}{o:>10.2f}{n:>10.2f}{n - o:>+10.2f}{flag}")
        model.freeze_linear()
        learner.save("lineair")
        print(f"\nBevroren en bewaard in {CHECKPOINTS}/NnueModel_lineair (startpunt van --stap nnue)")
        w_mg_new, w_eg_new = model.weights_cp()
        return {"a0": a0, "resultaat": result, "epochs": len(train_losses),
                "gewichten_mg": dict(zip(NNUE_MG, w_mg_new.tolist())), "gewichten_eg": dict(zip(NNUE_EG, w_eg_new.tolist()))}

    ## FREEZE, VERGELIJKING EN EXPORT
    model.freeze()
    if args.vergelijk:
        old = compare_old(args, learner, valid_dataset, device)
        ok = result["val"]["correlatie"] >= 0.72 and all(r["nnue"]["verlies"] < r["oud"]["verlies"] for r in old.values())
        print(f"\nKwaliteitscriterium (correlatie >= 0,72 op val en lager verlies dan elk oud model): {'gehaald' if ok else 'NIET gehaald'}")
    else:
        old, ok = {}, None
        print(f"\nVergelijking met de oude modellen overgeslagen (--vergelijk om die te doen). "
              f"Correlatie op val: {result['val']['correlatie']:.3f} (criterium: >= 0,72); het speelniveau meet je met play_match.")
    model.to("cpu")
    saved = None
    if args.export:
        with open(Path(args.data) / "meta.json" if Path(args.data).is_dir() else args.data, "rb") as f:  # een map: de meta.json
            sha = hashlib.file_digest(f, "sha256").hexdigest()[:16]
        meta = {"data": Path(args.data).name, "data_sha256": sha, "train_stellingen": len(train_dataset),
                "epochs_gedraaid": len(train_losses),
                "hyperparameters": {"K": args.K, "lr_nnue": args.lr, "batch": args.batch_size, "seed": args.seed,
                                    "lr_plateau": args.lr_plateau},
                "resultaat": {**result, "vorige_val": a0["val"], "oude_modellen_p0": old}}
        saved = save_nnue(model, GEWICHTEN, meta, names=([c[3:] for c in NNUE_MG], [c[3:] for c in NNUE_EG]))
        print(f"\nVastgezet in {saved}")
    else:
        print("\nNIET vastgezet: gebruik --export om nnue_v<n>.json te schrijven.")
    return {"a0": a0, "resultaat": result, "epochs": len(train_losses), "oud": old, "criterium": ok, "bestand": saved}


if __name__ == "__main__":
    main()
