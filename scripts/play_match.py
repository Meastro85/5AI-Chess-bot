"""Laat de ChessAgent een reeks partijen tegen Stockfish spelen (de meetlat).

Voorbeeld (vanuit de map 5AI-Chess-bot-main):
    python scripts\\play_match.py --stockfish "<pad naar stockfish.exe>" --games 20 --skills 0,2,4,6

Het pad naar Stockfish kan ook in de omgevingsvariabele STOCKFISH_PATH of
UCI_ENGINE_PATH staan.
"""

import argparse
import multiprocessing
import os
import sys
from pathlib import Path

# zodat 'fiveaichess' ook gevonden wordt als je 'python scripts\play_match.py' draait
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fiveaichess.agents.chess_agent import ChessAgent  # noqa: E402
from fiveaichess.heuristics import config as heuristics_config  # noqa: E402
from fiveaichess.match import (  # noqa: E402
    MAX_PLIES,
    StockfishPlayer,
    append_results_csv,
    bot_action_function,
    break_even_level,
    now_stamp,
    run_match,
    summarize,
    to_pgn,
)
from fiveaichess.utilities.endgame_utility import EndgameUtility  # noqa: E402
from fiveaichess.utilities.material_utility import MaterialUtility  # noqa: E402
from fiveaichess.utilities.middlegame_utility import MiddlegameUtility  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stockfish", default=os.getenv("STOCKFISH_PATH") or os.getenv("UCI_ENGINE_PATH"),
                   help="pad naar stockfish.exe")
    p.add_argument("--skills", default="0,2,4,6", help="Stockfish Skill Levels (0-20), kommagescheiden")
    p.add_argument("--games", type=int, default=20, help="partijen per niveau (even aantal, voor gepaarde openingen)")
    p.add_argument("--bot-time", type=float, default=0.1, help="denktijd van de bot per zet (s)")
    p.add_argument("--bot-depth", type=int, default=8, help="maximale zoekdiepte van de bot")
    p.add_argument("--bot-quiescence", action="store_true",
                   help="zet quiescence-search aan (ticket 8)")
    p.add_argument("--bot-opening", action="store_true",
                   help="speel de opening met de Engelse-openingsheuristic (ticket 9)")
    p.add_argument("--bot-no-tt", action="store_true",
                   help="schakel de transpositietabel uit voor een A/B-baseline")
    p.add_argument("--bot-midgame", action="store_true",
                   help="gebruik de middenspel-evaluatie in plaats van alleen materiaal (ticket 10)")
    p.add_argument("--white-profile", default=None,
                   help="openingen als wit (kommagescheiden): english, italian. Standaard beide (ticket 9)")
    p.add_argument("--black-profile", default=None,
                   help="openingen als zwart tegen 1.e4: italian, caro, french, sicilian. Standaard alle vier")
    p.add_argument("--bot-endgame", action="store_true",
                   help="middenspel- en eindspel-evaluatie, ingeblend naar de fase (ticket 11); vervangt --bot-midgame")
    p.add_argument("--bot-fixed-depth", type=int, default=None,
                   help="zoek vast op deze diepte in plaats van met de klok")
    p.add_argument("--workers", type=int, default=1,
                   help="aantal partijparen tegelijk (eigen Stockfish per proces); houd het onder je vrije CPU-kernen")
    p.add_argument("--sf-time", type=float, default=0.05, help="denktijd van Stockfish per zet (s)")
    p.add_argument("--opening-plies", type=int, default=4, help="aantal willekeurige openingszetten")
    p.add_argument("--max-plies", type=int, default=MAX_PLIES, help="afbreken (remise) na zoveel plies")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="reports/match.pgn", help="PGN met alle partijen")
    p.add_argument("--csv", default="reports/results.csv", help="logboek met één rij per niveau")
    p.add_argument("--label", default="", help="vrije tekst in het logboek, bv. 'ticket 6'")
    p.add_argument("--mg-gewichten", default=None, metavar="PAD",
                   help="vastgezette middenspelgewichten uit ticket 13 (data/gewichten/mg_weights_v<n>.json); "
                        "standaard actief.json, 'geen' = beginwaarden (v0)")
    p.add_argument("--nnue", default=None, metavar="PAD",
                   help="spec 10: evaluatiemodel heuristiek + NNUE (data/gewichten/nnue_v<n>.json); standaard die uit "
                        "actief.json, 'geen' = zonder NNUE")
    p.add_argument("--safety-margin", type=float, default=None, metavar="PIONNEN",
                   help="spec 10: SAFETY_MARGIN in de opening (max. verlies in pionnen t.o.v. de beste zet), om te kalibreren")
    p.add_argument("--mg-volledig", action="store_true",
                   help="middenspel met alle 23 kenmerken: de bot van vóór spec 10, als basislijn (samen met --nnue geen)")
    p.add_argument("--mg-correctie", default=None, metavar="PAD",
                   help="MLP-correctie uit ticket 13 fase 2a (data/gewichten/mg_correctie_2a_v<n>.json), getraind op "
                        "dezelfde lineaire gewichten; standaard die uit actief.json, 'geen' = zonder correctie")
    p.add_argument("--mg-cnn", default=None, metavar="PAD",
                   help="cnn uit ticket 13 fase 2b (data/gewichten/mg_cnn_v<n>.json): de bot schat er de diepte van de stelling mee "
                        "en verdeelt zijn tijd daarnaar (numpy nodig); standaard dat uit actief.json, 'geen' = zonder")
    p.add_argument("--mg-cnn-eval", action="store_true",
                   help="gebruik het cnn ook als middenspel-evaluatie in elk blad (in plaats van de mlp-correctie); "
                        "veel trager per stelling, dus de bot zoekt minder diep")
    args = p.parse_args(argv)

    if not args.stockfish:
        p.error("geef het pad naar Stockfish op met --stockfish of via STOCKFISH_PATH")
    if args.mg_gewichten not in (None, "geen") and not Path(args.mg_gewichten).is_file():
        p.error(f"--mg-gewichten: bestand niet gevonden: {args.mg_gewichten}")
    if args.mg_correctie not in (None, "geen") and not Path(args.mg_correctie).is_file():
        p.error(f"--mg-correctie: bestand niet gevonden: {args.mg_correctie}")
    if args.mg_cnn not in (None, "geen") and not Path(args.mg_cnn).is_file():
        p.error(f"--mg-cnn: bestand niet gevonden: {args.mg_cnn}")
    if args.workers < 1:
        p.error("--workers moet minstens 1 zijn")
    if args.games < 2 or args.games % 2:
        p.error("--games moet een even getal van minstens 2 zijn (gepaarde openingen)")
    try:
        args.skill_list = [int(s) for s in args.skills.split(",") if s.strip() != ""]
    except ValueError:
        p.error("--skills moet een lijst gehele getallen zijn, bv. 0,2,4,6")
    if not args.skill_list or any(not 0 <= s <= 20 for s in args.skill_list):
        p.error("--skills: elk niveau moet tussen 0 en 20 liggen")
    for name, allowed in (("white_profile", ("english", "italian")),
                          ("black_profile", ("italian", "caro", "french", "sicilian"))):
        value = getattr(args, name)
        chosen = tuple(s.strip() for s in value.split(",") if s.strip()) if value else None
        if value is not None and (not chosen or any(c not in allowed for c in chosen)):
            p.error(f"--{name.replace('_', '-')}: kies uit {', '.join(allowed)}")
        setattr(args, name, chosen)
    return args


def _apply_profiles(args):
    if args.white_profile:
        heuristics_config.WHITE_PROFILES = args.white_profile
    if args.black_profile:
        heuristics_config.BLACK_VS_E4 = args.black_profile


def _play_pair(task):
    """Speel partij 2k en 2k+1 (zelfde opening, kleuren omgewisseld) met een eigen agent en Stockfish."""
    args, skill, pair = task
    _apply_profiles(args)  # nodig in een nieuw proces (Windows start geen kopie van de config)
    fixed = args.bot_fixed_depth is not None
    agent = ChessAgent(
        EndgameUtility() if args.bot_endgame else MiddlegameUtility() if args.bot_midgame else MaterialUtility(),
        max(5.0, args.bot_time),
        depth=args.bot_fixed_depth if fixed else args.bot_depth,
        seed=args.seed + pair,  # per paar een eigen zaad: de uitslag hangt niet van --workers af
        timed=not fixed,
        use_quiescence=args.bot_quiescence,
        use_opening=args.bot_opening,
        use_tt=not args.bot_no_tt,
    )
    with StockfishPlayer(args.stockfish, skill, args.sf_time) as stockfish:
        games = run_match(bot_action_function(agent, args.bot_time), stockfish.action, 0, seed=args.seed,
                          opening_plies=args.opening_plies, max_plies=args.max_plies,
                          on_new_game=stockfish.new_game, ids=(2 * pair, 2 * pair + 1))
        return pair, stockfish.name, games


def main(argv=None) -> int:
    args = parse_args(argv)
    _apply_profiles(args)
    if args.mg_gewichten:
        os.environ["FIVEAICHESS_MG_WEIGHTS"] = args.mg_gewichten  # workers zijn aparte processen en lezen dit bij het importeren
        heuristics_config.load_mg_weights(args.mg_gewichten)
        heuristics_config.load_mg_correction("geen")  # de correctie en het cnn in actief.json horen bij andere gewichten
        heuristics_config.load_mg_cnn("geen")
    if args.nnue:
        os.environ["FIVEAICHESS_NNUE"] = args.nnue  # workers lezen dit bij het importeren
        if args.nnue == "geen":
            heuristics_config.MG_NNUE = heuristics_config.MG_NNUE_FILE = heuristics_config.EG_WEIGHTS = None
        else:
            heuristics_config.load_nnue(args.nnue)
    if args.safety_margin is not None:
        os.environ["FIVEAICHESS_SAFETY_MARGIN"] = str(args.safety_margin)  # workers lezen dit bij het importeren
        heuristics_config.SAFETY_MARGIN = args.safety_margin
    if args.mg_volledig:
        os.environ["FIVEAICHESS_MG_VOLLEDIG"] = "1"
        heuristics_config.MG_FULL = True
    if args.mg_correctie:
        os.environ["FIVEAICHESS_MG_CORRECTIE"] = args.mg_correctie
        heuristics_config.load_mg_correction(args.mg_correctie)
    if args.mg_cnn:
        os.environ["FIVEAICHESS_MG_CNN"] = args.mg_cnn
        heuristics_config.load_mg_cnn(args.mg_cnn)
    if args.mg_cnn_eval:
        if not heuristics_config.MG_CNN:
            sys.exit("--mg-cnn-eval: er is geen cnn geladen; geef --mg-cnn op of zet er een in actief.json")
        os.environ["FIVEAICHESS_MG_CNN_EVAL"] = "1"
        heuristics_config.MG_CNN_EVAL = True
    fixed = args.bot_fixed_depth is not None

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("", encoding="utf-8")  # nieuwe run = nieuw PGN-bestand

    bot_mode = f"vaste diepte {args.bot_fixed_depth}" if fixed else f"max diepte {args.bot_depth}, {args.bot_time}s per zet"
    if args.bot_quiescence:
        bot_mode += ", met quiescence"
    if args.bot_no_tt:
        bot_mode += ", zonder transpositietabel"
    if args.bot_endgame:
        bot_mode += ", met middenspel- en eindspel-evaluatie"
    elif args.bot_midgame:
        bot_mode += ", met middenspel-evaluatie"
    if args.bot_opening:
        bot_mode += f", met openingsheuristic (wit: {','.join(heuristics_config.WHITE_PROFILES)}; zwart tegen e4: {','.join(heuristics_config.BLACK_VS_E4)})"
    mg_file = heuristics_config.MG_WEIGHTS_FILE  # ook als het uit actief.json komt
    if mg_file and not heuristics_config.MG_NNUE_FILE:  # met een NNUE komen de gewichten uit dat bestand
        bot_mode += f", middenspelgewichten {Path(mg_file).name}"
    if args.safety_margin is not None:
        bot_mode += f", SAFETY_MARGIN {args.safety_margin}"
    if heuristics_config.MG_FULL:
        bot_mode += ", middenspel met 23 kenmerken (vóór spec 10)"
    if heuristics_config.MG_NNUE_FILE:
        bot_mode += f", met NNUE {Path(heuristics_config.MG_NNUE_FILE).name} (gewichten mg en eg uit dat bestand)"
    corr_file = heuristics_config.MG_CORRECTION_FILE
    cnn_file = heuristics_config.MG_CNN_FILE
    if cnn_file:
        bot_mode += f", met cnn {Path(cnn_file).name} (diepteschatting stuurt de tijd"
        bot_mode += ", en evaluatie in elk blad)" if args.mg_cnn_eval else ")"
    if args.mg_cnn_eval:
        corr_file = None  # het cnn vervangt de mlp-correctie
    mg_tag = " + ".join(Path(f).name for f in (mg_file, corr_file, cnn_file) if f)  # voor het logboek
    if args.mg_cnn_eval:
        mg_tag += " (cnn-eval)"
    if corr_file:
        bot_mode += f", met correctie {Path(corr_file).name}"
    if args.workers > 1:
        bot_mode += f", {args.workers} partijparen tegelijk"
        if not fixed:
            print("Let op: met klokzoeken krijgt de bot minder rekenkracht als --workers groter is dan je vrije kernen.")
    print(f"ChessAgent ({bot_mode}) tegen Stockfish, {args.games} partijen per niveau, seed {args.seed}", flush=True)

    summaries = {}
    pool = multiprocessing.Pool(args.workers) if args.workers > 1 else None
    for skill in args.skill_list:
        print(f"\nSkill Level {skill}", flush=True)
        tasks = [(args, skill, pair) for pair in range(args.games // 2)]
        by_pair = {}
        for pair, name, pair_games in (pool.imap_unordered(_play_pair, tasks) if pool else map(_play_pair, tasks)):
            by_pair[pair] = pair_games
            for i, game in zip((2 * pair, 2 * pair + 1), pair_games):
                kleur = "wit" if game.bot_white else "zwart"
                extra = ", afgebroken" if game.truncated else ""
                print(f"  partij {i + 1}/{args.games}: {game.result} (bot {kleur}, {game.plies} plies{extra})", flush=True)
        games = [g for pair in sorted(by_pair) for g in by_pair[pair]]
        summary = summarize([g.score for g in games])
        summaries[skill] = summary

        with open(out, "a", encoding="utf-8") as f:
            for i, g in enumerate(games):
                white, black = ("ChessAgent", name) if g.bot_white else (name, "ChessAgent")
                pgn = to_pgn(g, white, black, i + 1, {"SkillLevel": str(skill)})
                print(pgn, file=f, end="\n\n")

        append_results_csv(args.csv, {
            "datum": now_stamp(), "label": f"{args.label} [mg: {mg_tag}]".strip() if mg_tag else args.label, "engine": name, "skill": skill,
            "partijen": summary.games, "winst": summary.wins, "remise": summary.draws,
            "verlies": summary.losses, "score": f"{summary.score:.3f}",
            "interval_laag": f"{summary.low:.3f}", "interval_hoog": f"{summary.high:.3f}",
            "afgebroken": sum(g.truncated for g in games),
            "gem_plies": f"{sum(g.plies for g in games) / len(games):.1f}",
            "bot_tijd": args.bot_time, "bot_vaste_diepte": args.bot_fixed_depth or "",
            "bot_max_diepte": "" if fixed else args.bot_depth, "sf_tijd": args.sf_time,
            "seed": args.seed, "opening_plies": args.opening_plies,
        })

    if pool:
        pool.close()
    print("\nSamenvatting (score = (winst + remise/2) / partijen, met 95%-interval)")
    print("niveau   W   R   V   score   interval")
    for skill, s in summaries.items():
        print(f"{skill:>6} {s.wins:>3} {s.draws:>3} {s.losses:>3}   {s.score:.2f}   {s.low:.2f} - {s.high:.2f}")
    level = break_even_level(summaries)
    if level is None:
        print("Break-even niveau: geen (de bot haalt nergens 50%)")
    else:
        print(f"Break-even niveau: {level} (hoogste getest niveau met score >= 50%)")
    print(f"Partijen: {out}   Logboek: {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
