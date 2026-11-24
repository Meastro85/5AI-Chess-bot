from pathlib import Path

from chess import Board, Move

from fiveaichess.agents.agent import Agent
from fiveaichess.agents.endgame_phase_agent import EndgamePhaseAgent
from fiveaichess.agents.midgame_phase_agent import MidgamePhaseAgent
from fiveaichess.agents.opening_phase_agent import OpeningPhaseAgent
from fiveaichess.agents.phase_agent import PhaseAgent
from fiveaichess.utilities.game_phase_utility import GamePhase, GamePhaseUtility
from fiveaichess.utilities.utility import Utility


class ChessAgent(Agent):
    name = "ChessAgent"
    author = "Simon & Vincent"
    option_definitions = {
        "OnlineLearning": {
            "type": "check",
            "default": False,
        }
    }

    def __init__(
        self,
        utility: Utility,
        time_limit_move: float,
        opening_weights_path: str | Path | None = None,
    ):
        super().__init__(utility, time_limit_move)
        self.phase_utility = GamePhaseUtility()
        self.opening_agent = OpeningPhaseAgent(
            utility, time_limit_move, weights_path=opening_weights_path
        )
        self.phase_agents: dict[GamePhase, PhaseAgent] = {
            GamePhase.OPENING: self.opening_agent,
            GamePhase.MIDDLEGAME: MidgamePhaseAgent(utility, time_limit_move),
            GamePhase.ENDGAME: EndgamePhaseAgent(utility, time_limit_move),
        }

    def calculate_move(self, board: Board, constraints: dict[str, int] = {}) -> Move:
        phase = self.phase_utility.get_game_phase(board)
        phase_agent = self.phase_agents[phase]
        return phase_agent.calculate_move(board, constraints)

    def set_option(self, name: str, value: object) -> None:
        if name == "OnlineLearning":
            self.opening_agent.configure_learning(enabled=bool(value))

    def finish_game(self, result: str | None) -> None:
        self.opening_agent.finish_game(result)
