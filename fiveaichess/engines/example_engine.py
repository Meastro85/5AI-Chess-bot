from fiveaichess.agents.chess_agent import ChessAgent
from fiveaichess.utilities.material_utility import MaterialUtility
from fiveaichess.engines.uci_engine import UCIEngine

if __name__ == "__main__":
    # timed=True: de bot gebruikt de klok van de GUI; depth is de maximale diepte
    agent = ChessAgent(MaterialUtility(), 5.0, depth=8, timed=True)
    UCIEngine(agent).run()
