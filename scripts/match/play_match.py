"""Laat de ChessAgent een reeks partijen tegen Stockfish spelen (de meetlat).

Voorbeeld (vanuit de map 5AI-Chess-bot-main):
    python scripts\\match\\play_match.py --stockfish "<pad naar stockfish.exe>" --games 20 --skills 0,2,4,6 --klok 60+0.5

Beide spelers spelen tegen een echte klok (--klok basis+increment in seconden): de werkelijk
verbruikte bedenktijd wordt afgetrokken en wie door zijn vlag gaat, verliest. Per partij en per
niveau toont het script hoe diep de bot minstens (en gemiddeld) gezocht heeft in de opening,
het middenspel en het eindspel.

Het pad naar Stockfish kan ook in de omgevingsvariabele STOCKFISH_PATH of
UCI_ENGINE_PATH staan.
"""

import argparse
import multiprocessing
import os
import sys
import time
from pathlib import Path

# zodat 'fiveaichess' ook gevonden wordt als je 'python scripts\match\play_match.py' draait
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fiveaichess.agents.chess_agent import ChessAgent  # noqa: E402
from fiveaichess.heuristics import config as heuristics_config  # noqa: E402
from fiveaichess.match.diepte_grafiek import move_comment  # noqa: E402
from fiveaichess.match.wedstrijd import (  # noqa: E402
    MAX_PLIES,
    PHASES,
    Clock,
    game_phase,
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
    p.add_argument("--klok", default="10+0.1",
                   help="echte klok voor beide spelers: 'basis+increment' in seconden, bv. 60+0.5 of 180+2 "
                        "(standaard 10+0.1). 'geen' = oude modus met vaste denktijd per zet (--bot-time, --sf-time)")
    p.add_argument("--bot-time", type=float, default=0.1, help="alleen met --klok geen: denktijd van de bot per zet (s)")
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
    p.add_argument("--sf-time", type=float, default=0.05, help="alleen met --klok geen: denktijd van Stockfish per zet (s)")
    p.add_argument("--opening-plies", type=int, default=4, help="aantal willekeurige openingszetten")
    p.add_argument("--max-plies", type=int, default=MAX_PLIES, help="afbreken (remise) na zoveel plies")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="reports/match.pgn", help="PGN met alle partijen")
    p.add_argument("--csv", default="reports/results.csv", help="logboek met één rij per niveau")
    p.add_argument("--label", default="", help="vrije tekst in het logboek, bv. 'ticket 6'")
    p.add_argument("--mg-gewichten", default=None, metavar="PAD",
                   help="vastgezette middenspelgewichten uit ticket 13 (fiveaichess/gewichten/mg_weights_v<n>.json); "
                        "standaard actief.json, 'geen' = beginwaarden (v0)")
    p.add_argument("--nnue", default=None, metavar="PAD",
                   help="spec 10: evaluatiemodel heuristiek + NNUE (fiveaichess/gewichten/nnue_v<n>.json); standaard die uit "
                        "actief.json, 'geen' = zonder NNUE")
    p.add_argument("--safety-margin", type=float, default=None, metavar="PIONNEN",
                   help="spec 10: SAFETY_MARGIN in de opening (max. verlies in pionnen t.o.v. de beste zet), om te kalibreren")
    p.add_argument("--mg-volledig", action="store_true",
                   help="middenspel met alle 23 kenmerken: de bot van vóór spec 10, als basislijn (samen met --nnue geen)")
    p.add_argument("--mg-correctie", default=None, metavar="PAD",
                   help="MLP-correctie uit ticket 13 fase 2a (fiveaichess/gewichten/mg_correctie_2a_v<n>.json), getraind op "
                        "dezelfde lineaire gewichten; standaard die uit actief.json, 'geen' = zonder correctie")
    p.add_argument("--mg-cnn", default=None, metavar="PAD",
                   help="cnn uit ticket 13 fase 2b (fiveaichess/gewichten/mg_cnn_v<n>.json): de bot schat er de diepte van de stelling mee "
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
    if args.klok.strip().lower() == "geen":
        args.klok = None
    else:
        try:
            Clock.parse(args.klok)
        except ValueError:
            p.error("--klok: gebruik 'basis+increment' in seconden, bv. 60+0.5, of 'geen'")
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


def _with_depth_log(move_fn, agent, log: list, clock=None):
    """Omhulsel rond de zetfunctie van de bot: noteert per zet (ply, fase, diepte, bron).
    bron: 'zoek' (iteratieve verdieping / vaste diepte), 'heuristiek' (openingsheuristiek,
    diepte = veiligheidscontrole van 2 plies) of 'mat' (vroeg gestopt: gedwongen mat gevonden)."""
    def wrapped(board):
        phase = game_phase(board)
        before = clock.remaining[board.turn] if clock is not None else None  # klok vóór de zet (s)
        t0 = time.perf_counter()
        move = move_fn(board)
        elapsed = time.perf_counter() - t0
        source = ("heuristiek" if agent.last_from_opening
                  else "mat" if agent.last_mate_found else "zoek")
        log.append((len(board.move_stack), phase, agent.last_depth, source, elapsed, before))
        return move
    return wrapped


def depth_stats(logs) -> dict[str, dict]:
    """Per fase: minimum en gemiddelde van de afgewerkte diepte over de zoekzetten
    (zetten uit de openingsheuristiek en vroeg gevonden matten tellen apart)."""
    stats = {}
    for phase in PHASES:
        depths = [d for log in logs for (_, ph, d, src, *_) in log if ph == phase and src == "zoek"]
        stats[phase] = {
            "min": min(depths) if depths else None,
            "gem": sum(depths) / len(depths) if depths else None,
            "max": max(depths) if depths else None,
            "zetten": len(depths),
            "heuristiek": sum(1 for log in logs for (_, ph, _, src, *_) in log if ph == phase and src == "heuristiek"),
            "mat": sum(1 for log in logs for (_, ph, _, src, *_) in log if ph == phase and src == "mat"),
        }
    return stats


def _short(stats: dict) -> str:
    parts = []
    for phase in PHASES:
        st = stats[phase]
        if st["zetten"]:
            parts.append(f"{phase} {st['min']}/{st['gem']:.1f}")
        elif st["heuristiek"]:
            parts.append(f"{phase} heur.")
        else:
            parts.append(f"{phase} -")
    return ", ".join(parts)


def _play_pair(task):
    """Speel partij 2k en 2k+1 (zelfde opening, kleuren omgewisseld) met een eigen agent en Stockfish."""
    args, skill, pair = task
    _apply_profiles(args)  # nodig in een nieuw proces (Windows start geen kopie van de config)
    fixed = args.bot_fixed_depth is not None
    clock = Clock.parse(args.klok) if args.klok else None
    agent = ChessAgent(
        EndgameUtility() if args.bot_endgame else MiddlegameUtility() if args.bot_midgame else MaterialUtility(),
        clock.base if clock else max(5.0, args.bot_time),  # bovengrens per zet; met klok begrenst de klok zelf
        depth=args.bot_fixed_depth if fixed else args.bot_depth,
        seed=args.seed + pair,  # per paar een eigen zaad: de uitslag hangt niet van --workers af
        timed=not fixed,
        use_quiescence=args.bot_quiescence,
        use_opening=args.bot_opening,
        use_tt=not args.bot_no_tt,
    )
    current: list = []
    logs: dict[int, list] = {}

    with StockfishPlayer(args.stockfish, skill, args.sf_time, clock=clock) as stockfish:
        def new_game(i):
            current.clear()
            stockfish.new_game(i)

        def game_done(i, game):
            logs[i] = list(current)

        bot = _with_depth_log(bot_action_function(agent, args.bot_time, clock=clock), agent, current, clock)
        games = run_match(bot, stockfish.action, 0, seed=args.seed,
                          opening_plies=args.opening_plies, max_plies=args.max_plies,
                          on_new_game=new_game, on_game_done=game_done,
                          ids=(2 * pair, 2 * pair + 1), clock=clock)
        return pair, stockfish.name, games, [logs[2 * pair], logs[2 * pair + 1]]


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

    if args.klok:
        bot_mode = f"vaste diepte {args.bot_fixed_depth}" if fixed else f"max diepte {args.bot_depth}"
        bot_mode += f", echte klok {args.klok} (s) voor bot én Stockfish"
        if fixed:
            print("Let op: met --bot-fixed-depth negeert de bot de klok en kan hij op tijd verliezen.")
    else:
        bot_mode = f"vaste diepte {args.bot_fixed_depth}" if fixed else f"max diepte {args.bot_depth}, {args.bot_time}s per zet"
        bot_mode += f", vaste denktijd (geen klok; Stockfish {args.sf_time}s per zet)"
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
    level_depths = {}
    pool = multiprocessing.Pool(args.workers) if args.workers > 1 else None
    for skill in args.skill_list:
        print(f"\nSkill Level {skill}", flush=True)
        tasks = [(args, skill, pair) for pair in range(args.games // 2)]
        by_pair = {}
        logs_by_pair = {}
        for pair, name, pair_games, pair_logs in (pool.imap_unordered(_play_pair, tasks) if pool else map(_play_pair, tasks)):
            by_pair[pair] = pair_games
            logs_by_pair[pair] = pair_logs
            for i, game, log in zip((2 * pair, 2 * pair + 1), pair_games, pair_logs):
                kleur = "wit" if game.bot_white else "zwart"
                extra = ", afgebroken" if game.truncated else ""
                if game.time_forfeit:
                    flagged_bot = game.clock_left.get(game.bot_white, 0) < 0
                    extra += ", bot door zijn vlag" if flagged_bot else ", Stockfish door zijn vlag"
                if game.clock_left:
                    extra += f", klok bot {game.clock_left[game.bot_white]:.1f}s / sf {game.clock_left[not game.bot_white]:.1f}s"
                print(f"  partij {i + 1}/{args.games}: {game.result} (bot {kleur}, {game.plies} plies{extra})"
                      f" | diepte min/gem: {_short(depth_stats([log]))}", flush=True)
        games = [g for pair in sorted(by_pair) for g in by_pair[pair]]
        logs = [log for pair in sorted(logs_by_pair) for log in logs_by_pair[pair]]
        summary = summarize([g.score for g in games])
        summaries[skill] = summary
        dstats = depth_stats(logs)
        level_depths[skill] = dstats
        print("  diepte van de bot op dit niveau (afgewerkte iteraties, alleen zoekzetten):")
        for phase in PHASES:
            st = dstats[phase]
            line = (f"    {phase:<10}: minstens {st['min']}, gemiddeld {st['gem']:.1f}, max {st['max']} ({st['zetten']} zetten)"
                    if st["zetten"] else f"    {phase:<10}: geen zoekzetten")
            if st["heuristiek"]:
                line += f"; {st['heuristiek']} zetten uit de openingsheuristiek (2 plies)"
            if st["mat"]:
                line += f"; {st['mat']} keer vroeg gestopt op gevonden mat"
            print(line, flush=True)
        forfeits_bot = sum(1 for g in games if g.time_forfeit and g.clock_left.get(g.bot_white, 0) < 0)
        forfeits_sf = sum(1 for g in games if g.time_forfeit and g.clock_left.get(not g.bot_white, 0) < 0)
        if args.klok:
            print(f"  verlies op tijd: bot {forfeits_bot}, Stockfish {forfeits_sf}", flush=True)

        with open(out, "a", encoding="utf-8") as f:
            for i, (g, log) in enumerate(zip(games, logs)):
                white, black = ("ChessAgent", name) if g.bot_white else (name, "ChessAgent")
                headers = {"SkillLevel": str(skill)}
                if args.klok:
                    headers["TimeControl"] = Clock.parse(args.klok).label()
                gstats = depth_stats([log])
                for phase in PHASES:
                    if gstats[phase]["zetten"]:
                        headers[f"BotMinDepth{phase.capitalize()}"] = str(gstats[phase]["min"])
                inc = Clock.parse(args.klok).increment if args.klok else 0.0
                comments = {ply: move_comment(d, src, elapsed, before, inc) for ply, _, d, src, elapsed, before in log}
                pgn = to_pgn(g, white, black, i + 1, headers, comments)
                print(pgn, file=f, end="\n\n")
        try:  # grafiek van de diepte per zet, na elk niveau bijgewerkt (ook bij een afgebroken run)
            from fiveaichess.match.diepte_grafiek import schrijf_grafiek
            schrijf_grafiek(out)
        except Exception as exc:  # de grafiek mag de wedstrijd nooit stoppen
            print(f"  (grafiek niet gemaakt: {exc})", flush=True)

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
            "klok": args.klok or "", "tijdverlies_bot": forfeits_bot if args.klok else "",
            "tijdverlies_sf": forfeits_sf if args.klok else "",
            **{f"{k}_diepte_{phase}": ("" if dstats[phase][k] is None else
                                      f"{dstats[phase][k]:.2f}" if k == "gem" else dstats[phase][k])
               for phase in PHASES for k in ("min", "gem")},
        })

    if pool:
        pool.close()
    print("\nSamenvatting (score = (winst + remise/2) / partijen, met 95%-interval)")
    print("niveau   W   R   V   score   interval")
    for skill, s in summaries.items():
        print(f"{skill:>6} {s.wins:>3} {s.draws:>3} {s.losses:>3}   {s.score:.2f}   {s.low:.2f} - {s.high:.2f}")
    print("\nMinimale (gemiddelde) zoekdiepte van de bot per fase")
    print("niveau   " + "  ".join(f"{ph:>12}" for ph in PHASES))
    for skill, dstats in level_depths.items():
        cells = []
        for ph in PHASES:
            st = dstats[ph]
            cells.append(f"{st['min']} ({st['gem']:.1f})".rjust(12) if st["zetten"] else "-".rjust(12))
        print(f"{skill:>6}   " + "  ".join(cells))
    level = break_even_level(summaries)
    if level is None:
        print("Break-even niveau: geen (de bot haalt nergens 50%)")
    else:
        print(f"Break-even niveau: {level} (hoogste getest niveau met score >= 50%)")
    print(f"Partijen: {out}   Logboek: {args.csv}   Diepte-grafiek: {out.with_suffix('.html')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
