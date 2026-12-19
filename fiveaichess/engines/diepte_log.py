"""Logboek van de zoekdiepte per zet als de bot als UCI-engine draait (bv. in En Croissant).

Elke botzet wordt als een regel JSON toegevoegd aan het logboek (standaard reports/En_Croissant_Logger/uci_diepte.jsonl,
relatief aan de map waarin de engine start; fiveaichess.bat start in de projectmap). Met de omgevingsvariabele
FIVEAICHESS_LOG kies je een ander pad, 'geen' zet het logboek uit.
`scripts/match/plot_diepte.py reports/En_Croissant_Logger/uci_diepte.jsonl` maakt er dezelfde grafiek van als voor play_match.
"""

import json
import os
import time
from pathlib import Path

import chess

DEFAULT_PATH = Path("reports") / "En_Croissant_Logger" / "uci_diepte.jsonl"


def source_of(agent) -> str:
    """'heuristiek' (openingsheuristiek), 'mat' (vroeg gestopt op gevonden mat) of 'zoek'."""
    if getattr(agent, "last_from_opening", False):
        return "heuristiek"
    return "mat" if getattr(agent, "last_mate_found", False) else "zoek"


class DepthLog:
    def __init__(self, path: str | Path | None = None):
        value = path if path is not None else os.getenv("FIVEAICHESS_LOG")
        self.path = None if (value or "").lower() == "geen" else Path(value) if value else DEFAULT_PATH
        self._game = None
        self._root = None
        self._last_ply = -1

    def _opponent(self, given: str) -> str:
        """Opgegeven tegenstander, anders de eerste regel van reports/tegenstander.txt (naast het logboek)."""
        if given:
            return given
        try:
            lines = (self.path.parent / "tegenstander.txt").read_text(encoding="utf-8").strip().splitlines()
            return lines[0].strip() if lines else ""
        except OSError:
            return ""

    def log(self, board: chess.Board, move: chess.Move, agent, constraints: dict, elapsed: float,
            opponent: str = "", engine: str = "") -> None:
        if self.path is None or not getattr(agent, "last_depth", 0):
            return
        ply = len(board.move_stack)
        root = board.root().fen()
        if self._game is None or root != self._root or ply <= self._last_ply:  # nieuwe partij
            self._game = time.strftime("%Y%m%d-%H%M%S")
        self._root, self._last_ply = root, ply
        own = constraints.get("wtime" if board.turn == chess.WHITE else "btime")
        entry = {
            "game": self._game, "root": root, "moves": [m.uci() for m in board.move_stack], "ply": ply,
            "tegenstander": self._opponent(opponent), "engine": engine,
            "move": move.uci(), "depth": agent.last_depth, "bron": source_of(agent),
            "nodes": getattr(agent, "nodes", 0), "tijd": round(elapsed, 3),
            "klok_ms": own, "inc_ms": constraints.get("winc" if board.turn == chess.WHITE else "binc"),
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            pass  # het logboek mag de engine nooit laten crashen
