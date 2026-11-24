from fiveaichess.agents.chess_agent import ChessAgent
from fiveaichess.utilities.example_utility import ExampleUtility
from fiveaichess.engines.uci_engine import UCIEngine

if __name__ == "__main__":
    utility = ExampleUtility()
    agent = ChessAgent(utility, 5.0, opening_weights_path="opening_q_weights_v7_stockfish.json")
    engine = UCIEngine(agent)
    engine.run()
