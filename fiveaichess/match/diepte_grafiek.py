"""Grafiek van de zoekdiepte van de bot per zet, uit een PGN van scripts/match/play_match.py.

play_match zet bij elke botzet een commentaar `{ d=6 }` (of `{ d=2 (heuristiek) }`, `{ d=5 (mat) }`).
Dit leest die terug en maakt één zelfstandige HTML-pagina (geen extra pakketten nodig): per partij een
grafiek met de diepte per zet, de fasen als gekleurde achtergrond en per punt een tooltip met de zet.
"""

import html
import json
import re
from pathlib import Path

import chess
import chess.pgn

from fiveaichess.match.wedstrijd import PHASES, game_phase

_DEPTH = re.compile(r"\bd=(\d+)(?: \((\w+)\))?")
_TIME = re.compile(r"\bt=(\d+(?:\.\d+)?)")
_CLK = re.compile(r"\[%clk (\d+):(\d+):(\d+(?:\.\d+)?)\]")
PHASE_COLORS = {"opening": "#cfe3ff", "middenspel": "#efefef", "eindspel": "#ffe2c2"}
W, H, L, R, T, B = 940, 250, 46, 14, 22, 32


def move_comment(depth: int, source: str, elapsed: float | None, clock_before: float | None, increment: float = 0.0) -> str:
    """PGN-commentaar bij een botzet: diepte, (bron), denktijd en de klok na de zet. Wordt hier teruggelezen."""
    text = f"d={depth}" + ("" if source == "zoek" else f" ({source})")
    if elapsed is not None:
        text += f" t={elapsed:.2f}"
        if clock_before is not None:
            left = max(0.0, clock_before - elapsed + increment)
            text += f" [%clk {int(left // 3600)}:{int(left % 3600 // 60):02d}:{left % 60:04.1f}]"
    return text


def lees_partijen(pgn_path) -> list[dict]:
    """Per partij: headers en per ply (ook die van de tegenstander) fase, zet en, voor de bot, diepte en bron."""
    games = []
    with open(pgn_path, encoding="utf-8") as f:
        while (g := chess.pgn.read_game(f)) is not None:
            bot_white = g.headers.get("White", "").startswith("ChessAgent")
            board = g.board()
            moves = []
            for node in g.mainline():
                bot = (board.turn == chess.WHITE) == bot_white
                m = _DEPTH.search(node.comment) if bot else None
                mt = _TIME.search(node.comment) if bot else None
                mc = _CLK.search(node.comment) if bot else None
                moves.append({
                    "ply": len(board.move_stack), "san": board.san(node.move), "phase": game_phase(board),
                    "bot": bot, "white": board.turn == chess.WHITE,
                    "depth": int(m.group(1)) if m else None,
                    "source": (m.group(2) or "zoek") if m else None,
                    "tijd": float(mt.group(1)) if mt else None,
                    "klok": int(mc.group(1)) * 3600 + int(mc.group(2)) * 60 + float(mc.group(3)) if mc else None,
                })
                board.push(node.move)
            games.append({"headers": dict(g.headers), "bot_white": bot_white, "moves": moves})
    return games


def _stats(moves) -> dict:
    """Per fase minimum en gemiddelde over de zoekzetten, en het minimum zelf (voor de rode markering)."""
    out = {}
    for ph in PHASES:
        d = [m["depth"] for m in moves if m["phase"] == ph and m["source"] == "zoek" and m["depth"] is not None]
        out[ph] = (min(d), sum(d) / len(d), len(d)) if d else None
    return out


def _svg(game, ymax) -> str:
    moves = game["moves"]
    n = max(1, len(moves))
    pw, ph_ = W - L - R, H - T - B
    x = lambda ply: L + (ply + 0.5) / n * pw
    y = lambda d: T + (1 - d / ymax) * ph_
    stats = _stats(moves)
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img">']

    start = 0  # fasevlakken
    for i in range(1, len(moves) + 1):
        if i == len(moves) or moves[i]["phase"] != moves[start]["phase"]:
            x0, x1 = L + start / n * pw, L + i / n * pw
            phase = moves[start]["phase"]
            parts.append(f'<rect x="{x0:.1f}" y="{T}" width="{x1 - x0:.1f}" height="{ph_}" fill="{PHASE_COLORS[phase]}"/>')
            if x1 - x0 > 50:
                parts.append(f'<text x="{x0 + 4:.1f}" y="{T + 12}" font-size="11" fill="#666">{phase}</text>')
            start = i

    step = 1 if ymax <= 12 else 2 if ymax <= 24 else 5
    for d in range(0, ymax + 1, step):  # y-as
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{y(d):.1f}" y2="{y(d):.1f}" stroke="#bbb" stroke-width="0.5"/>')
        parts.append(f'<text x="{L - 6}" y="{y(d) + 4:.1f}" font-size="11" text-anchor="end" fill="#444">{d}</text>')
    for ply in range(0, len(moves), 20):  # x-as: zetnummer per 10 zetten
        parts.append(f'<text x="{x(ply):.1f}" y="{H - 12}" font-size="11" text-anchor="middle" fill="#444">{ply // 2 + 1}</text>')
    parts.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 1}" font-size="11" text-anchor="middle" fill="#444">zetnummer</text>')
    parts.append(f'<text x="12" y="{T + ph_ / 2:.0f}" font-size="11" fill="#444" transform="rotate(-90 12 {T + ph_ / 2:.0f})" text-anchor="middle">diepte</text>')

    search = [m for m in moves if m["source"] == "zoek"]  # lijn door de zoekzetten
    if len(search) > 1:
        pts = " ".join(f"{x(m['ply']):.1f},{y(m['depth']):.1f}" for m in search)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="#1f5fbf" stroke-width="1.2" opacity="0.6"/>')
    for m in moves:
        if m["depth"] is None:
            continue
        low = m["source"] == "zoek" and stats[m["phase"]] and m["depth"] == stats[m["phase"]][0]
        nr = f"{m['ply'] // 2 + 1}{'.' if m['white'] else '...'}"
        tip = f"zet {nr} {m['san']}: diepte {m['depth']} ({m['source']}), {m['phase']}" + (" - minimum in deze fase" if low else "")
        if m["source"] == "heuristiek":
            mark = f'<circle cx="{x(m["ply"]):.1f}" cy="{y(m["depth"]):.1f}" r="3.2" fill="#fff" stroke="#1f5fbf" stroke-width="1.4">'
        elif m["source"] == "mat":
            mark = f'<circle cx="{x(m["ply"]):.1f}" cy="{y(m["depth"]):.1f}" r="3.4" fill="#2a9d4a">'
        else:
            mark = (f'<circle cx="{x(m["ply"]):.1f}" cy="{y(m["depth"]):.1f}" r="{4 if low else 3}" fill="{"#d62728" if low else "#1f5fbf"}">')
        parts.append(f"{mark}<title>{html.escape(tip)}</title></circle>")
    parts.append("</svg>")
    return "".join(parts)


def _tijd_svg(game, tmax, cmax) -> str:
    """Twee panelen onder elkaar met dezelfde x-as: denktijd per zet (staven) en resterende klok (lijn)."""
    moves = game["moves"]
    n = max(1, len(moves))
    pw, ph_, gap = W - L - R, 105, 34
    height = T + 2 * ph_ + gap + B
    x = lambda ply: L + (ply + 0.5) / n * pw
    parts = [f'<svg viewBox="0 0 {W} {height}" width="100%" role="img">']
    panels = (("denktijd per zet (s)", "tijd", tmax), ("resterende klok (s)", "klok", cmax))
    for k, (title, key, ymax) in enumerate(panels):
        top = T + k * (ph_ + gap)
        y = lambda v, top=top, ymax=ymax: top + (1 - v / ymax) * ph_
        start = 0
        for i in range(1, len(moves) + 1):
            if i == len(moves) or moves[i]["phase"] != moves[start]["phase"]:
                x0, x1 = L + start / n * pw, L + i / n * pw
                parts.append(f'<rect x="{x0:.1f}" y="{top}" width="{x1 - x0:.1f}" height="{ph_}" fill="{PHASE_COLORS[moves[start]["phase"]]}"/>')
                start = i
        for i in range(5):
            v = ymax * i / 4
            parts.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#bbb" stroke-width="0.5"/>')
            parts.append(f'<text x="{L - 6}" y="{y(v) + 4:.1f}" font-size="11" text-anchor="end" fill="#444">{v:.0f}</text>')
        parts.append(f'<text x="{L}" y="{top - 6}" font-size="12" fill="#333">{title}</text>')
        pts = [m for m in moves if m[key] is not None]
        if key == "tijd":
            bw = max(1.5, pw / n * 0.7)
            for m in pts:
                nr = f"{m['ply'] // 2 + 1}{'.' if m['white'] else '...'}"
                tip = html.escape("zet %s %s: %.2f s, diepte %s" % (nr, m["san"], m["tijd"], m["depth"]))
                parts.append(f'<rect x="{x(m["ply"]) - bw / 2:.1f}" y="{y(m["tijd"]):.1f}" width="{bw:.1f}" height="{max(0.5, top + ph_ - y(m["tijd"])):.1f}" fill="#1f5fbf">'
                             f'<title>{tip}</title></rect>')
        else:
            if len(pts) > 1:
                line = " ".join(f"{x(m['ply']):.1f},{y(m['klok']):.1f}" for m in pts)
                parts.append(f'<polyline points="{line}" fill="none" stroke="#2a9d4a" stroke-width="1.4"/>')
            for m in pts:
                nr = f"{m['ply'] // 2 + 1}{'.' if m['white'] else '...'}"
                tip = html.escape("zet %s %s: nog %.1f s op de klok" % (nr, m["san"], m["klok"]))
                parts.append(f'<circle cx="{x(m["ply"]):.1f}" cy="{y(m["klok"]):.1f}" r="2.6" fill="#2a9d4a">'
                             f'<title>{tip}</title></circle>')
    bottom = T + 2 * ph_ + gap
    for ply in range(0, len(moves), 20):
        parts.append(f'<text x="{x(ply):.1f}" y="{bottom + 15}" font-size="11" text-anchor="middle" fill="#444">{ply // 2 + 1}</text>')
    parts.append(f'<text x="{(L + W - R) / 2:.0f}" y="{bottom + 27}" font-size="11" text-anchor="middle" fill="#444">zetnummer</text></svg>')
    return "".join(parts)


def maak_html(games: list[dict], titel: str = "Zoekdiepte van de bot per zet") -> str:
    depths = [m["depth"] for g in games for m in g["moves"] if m["depth"] is not None]
    ymax = max(4, max(depths, default=4))
    tmax = max([m["tijd"] for g in games for m in g["moves"] if m["tijd"] is not None] or [1.0])
    cmax = max([m["klok"] for g in games for m in g["moves"] if m["klok"] is not None] or [1.0])
    blocks = []
    for g in games:
        h = g["headers"]
        stats = _stats(g["moves"])
        stat_txt = " &middot; ".join(
            f"{ph}: min {s[0]}, gem {s[1]:.1f} ({s[2]} zetten)" if s else f"{ph}: geen zoekzetten" for ph, s in stats.items())
        kleur = "wit" if g["bot_white"] else "zwart"
        skill = h.get("SkillLevel")
        tegenstander = h.get("Black") if g["bot_white"] else h.get("White")
        botnaam = h.get("White") if g["bot_white"] else h.get("Black")
        wie = f"Stockfish Skill {html.escape(skill)}" if skill else html.escape(tegenstander or "tegenstander")
        extra = f", {h['Termination']}" if h.get("Termination") else ""
        blocks.append(
            f'<section><h2>Partij {html.escape(h.get("Round", "?"))} &ndash; {wie}, '
            f'bot {kleur}, uitslag {html.escape(h.get("Result", "?"))}{html.escape(extra)}</h2>'
            f'<p class="s">bot: {html.escape(botnaam or "")} &middot; tegenstander: {html.escape(tegenstander or "")} &middot; {stat_txt}</p>{_svg(g, ymax)}'
            + (_tijd_svg(g, tmax, cmax) if any(m["tijd"] is not None or m["klok"] is not None for m in g["moves"]) else "")
            + '</section>')
    legend = ('<p class="s"><b>Legenda:</b> blauwe punt = zoekzet (afgewerkte diepte) &middot; rood = laagste diepte van die fase in de partij &middot; '
              'open cirkel = openingsheuristiek (altijd 2 plies) &middot; groen = vroeg gestopt op gevonden mat &middot; '
              'achtergrond: blauw opening, grijs middenspel, oranje eindspel. Beweeg over een punt voor de zet. '
              'Eronder (als de partij met tijdgegevens is gespeeld): de denktijd per zet en de resterende klok van de bot.</p>')
    return (f'<!DOCTYPE html><html lang="nl"><meta charset="utf-8"><title>{html.escape(titel)}</title>'
            '<style>body{font-family:system-ui,sans-serif;max-width:1000px;margin:20px auto;padding:0 12px;color:#222}'
            'h1{font-size:20px}h2{font-size:15px;margin:22px 0 2px}.s{font-size:12px;color:#555;margin:2px 0 4px}'
            'section{border-bottom:1px solid #ddd;padding-bottom:8px}</style>'
            f'<h1>{html.escape(titel)}</h1>{legend}{"".join(blocks) or "<p>Geen partijen in dit PGN.</p>"}</html>')


def pgn_uit_log(jsonl_path, pgn_path, tegenstander: str | None = None) -> Path:
    """Zet het UCI-logboek (fiveaichess/engines/diepte_log.py) om in een PGN met dezelfde commentaren als play_match,
    plus [%clk] met de resterende tijd van de bot, zodat ook En Croissant de klok toont."""
    games: dict[str, list[dict]] = {}
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                e = json.loads(line)
                games.setdefault(e["game"], []).append(e)
    with open(pgn_path, "w", encoding="utf-8") as out:
        for n, entries in enumerate(games.values(), 1):
            last = max(entries, key=lambda e: e["ply"])
            moves = last["moves"] + [last["move"]]
            bot_white = entries[0]["ply"] % 2 == 0
            bot = next((e["engine"] for e in reversed(entries) if e.get("engine")), "ChessAgent")
            opp = next((e["tegenstander"] for e in reversed(entries) if e.get("tegenstander")), tegenstander or "tegenstander")
            game = chess.pgn.Game()
            game.headers.update({"Event": "ChessAgent als UCI-engine", "Round": str(n),
                                 "White": bot if bot_white else opp, "Black": opp if bot_white else bot, "Result": "*"})
            if last["root"] != chess.STARTING_FEN:
                game.setup(chess.Board(last["root"]))
            comments = {}
            for e in entries:
                before = None if e.get("klok_ms") is None else e["klok_ms"] / 1000
                comments[e["ply"]] = move_comment(e["depth"], e["bron"], e["tijd"], before, (e.get("inc_ms") or 0) / 1000)
            node = game
            for i, uci in enumerate(moves):
                node = node.add_variation(chess.Move.from_uci(uci))
                if i in comments:
                    node.comment = comments[i]
            print(game, file=out, end="\n\n")
    return Path(pgn_path)


def schrijf_grafiek(pgn_path, html_path=None) -> Path:
    html_path = Path(html_path) if html_path else Path(pgn_path).with_suffix(".html")
    html_path.write_text(maak_html(lees_partijen(pgn_path), f"Zoekdiepte van de bot per zet - {Path(pgn_path).name}"), encoding="utf-8")
    return html_path
