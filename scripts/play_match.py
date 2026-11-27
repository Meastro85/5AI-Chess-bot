"""Laat de ChessAgent een reeks partijen tegen Stockfish spelen (de meetlat).

Voorbeeld (vanuit de map 5AI-Chess-bot-main):
    python scripts\\play_match.py --stockfish "<pad naar stockfish.exe>" --games 20 --skills 0,2,4,6

Het pad naar Stockfish kan ook in de omgevingsvariabele STOCKFISH_PATH of
UCI_ENGINE_PATH staan.
"""

import argparse
import os
import sys
from pathlib import Path

# zodat 'fiveaichess' ook gevonden wordt als je 'python scripts\play_match.py' draait
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fiveaichess.agents.chess_agent import ChessAgent  # noqa: E402
from fiveaichess.match import (  # noqa: E402
    MAX_PLIES,
    StockfishPlayer,
    append_results_csv,
    bot_move_function,
    break_even_level,
    now_stamp,
    run_match,
    summarize,
    to_pgn,
)
from fiveaichess.utilities.material_utility import MaterialUtility  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stockfish", default=os.getenv("STOCKFISH_PATH") or os.getenv("UCI_ENGINE_PATH"),
                   help="pad naar stockfish.exe")
    p.add_argument("--skills", default="0,2,4,6", help="Stockfish Skill Levels (0-20), kommagescheiden")
    p.add_argument("--games", type=int, default=20, help="partijen per niveau (even aantal, voor gepaarde openingen)")
    p.add_argument("--bot-time", type=float, default=0.1, help="denktijd van de bot per zet (s)")
    p.add_argument("--bot-depth", type=int, default=8, help="maximale zoekdiepte van de bot")
    p.add_argument("--bot-fixed-depth", type=int, default=None,
                   help="zoek vast op deze diepte in plaats van met de klok")
    p.add_argument("--sf-time", type=float, default=0.05, help="denktijd van Stockfish per zet (s)")
    p.add_argument("--opening-plies", type=int, default=4, help="aantal willekeurige openingszetten")
    p.add_argument("--max-plies", type=int, default=MAX_PLIES, help="afbreken (remise) na zoveel plies")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="reports/match.pgn", help="PGN met alle partijen")
    p.add_argument("--csv", default="reports/results.csv", help="logboek met één rij per niveau")
    p.add_argument("--label", default="", help="vrije tekst in het logboek, bv. 'ticket 6'")
    p.add_argument("--bot-quiescence", action="store_true", help="laat de bot quiescence search gebruiken")
    args = p.parse_args(argv)

    if not args.stockfish:
        p.error("geef het pad naar Stockfish op met --stockfish of via STOCKFISH_PATH")
    if args.games < 2 or args.games % 2:
        p.error("--games moet een even getal van minstens 2 zijn (gepaarde openingen)")
    try:
        args.skill_list = [int(s) for s in args.skills.split(",") if s.strip() != ""]
    except ValueError:
        p.error("--skills moet een lijst gehele getallen zijn, bv. 0,2,4,6")
    if not args.skill_list or any(not 0 <= s <= 20 for s in args.skill_list):
        p.error("--skills: elk niveau moet tussen 0 en 20 liggen")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)

    fixed = args.bot_fixed_depth is not None
    agent = ChessAgent(
        MaterialUtility(),
        max(5.0, args.bot_time),
        depth=args.bot_fixed_depth if fixed else args.bot_depth,
        seed=args.seed,
        timed=not fixed,
        use_quiescence=args.bot_quiescence,
    )
    bot_move = bot_move_function(agent, args.bot_time)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("", encoding="utf-8")  # nieuwe run = nieuw PGN-bestand

    bot_mode = f"vaste diepte {args.bot_fixed_depth}" if fixed else f"max diepte {args.bot_depth}, {args.bot_time}s per zet"
    print(f"ChessAgent ({bot_mode}) tegen Stockfish, {args.games} partijen per niveau, seed {args.seed}", flush=True)

    summaries = {}
    for skill in args.skill_list:
        with StockfishPlayer(args.stockfish, skill, args.sf_time) as stockfish:
            print(f"\nSkill Level {skill} ({stockfish.name})", flush=True)

            def done(i, game, skill=skill):
                kleur = "wit" if game.bot_white else "zwart"
                extra = ", afgebroken" if game.truncated else ""
                print(f"  partij {i + 1}/{args.games}: {game.result} (bot {kleur}, {game.plies} plies{extra})", flush=True)

            games = run_match(bot_move, stockfish.move, args.games, seed=args.seed,
                              opening_plies=args.opening_plies, max_plies=args.max_plies,
                              on_new_game=stockfish.new_game, on_game_done=done)

            summary = summarize([g.score for g in games])
            summaries[skill] = summary

            with open(out, "a", encoding="utf-8") as f:
                for i, g in enumerate(games):
                    white, black = ("ChessAgent", stockfish.name) if g.bot_white else (stockfish.name, "ChessAgent")
                    pgn = to_pgn(g, white, black, i + 1, {"SkillLevel": str(skill)})
                    print(pgn, file=f, end="\n\n")

            append_results_csv(args.csv, {
                "datum": now_stamp(), "label": args.label, "engine": stockfish.name, "skill": skill,
                "partijen": summary.games, "winst": summary.wins, "remise": summary.draws,
                "verlies": summary.losses, "score": f"{summary.score:.3f}",
                "interval_laag": f"{summary.low:.3f}", "interval_hoog": f"{summary.high:.3f}",
                "afgebroken": sum(g.truncated for g in games),
                "gem_plies": f"{sum(g.plies for g in games) / len(games):.1f}",
                "bot_tijd": args.bot_time, "bot_vaste_diepte": args.bot_fixed_depth or "",
                "bot_max_diepte": "" if fixed else args.bot_depth, "sf_tijd": args.sf_time,
                "seed": args.seed, "opening_plies": args.opening_plies,
            })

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
