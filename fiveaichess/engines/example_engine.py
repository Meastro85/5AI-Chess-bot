from fiveaichess.agents.chess_agent import ChessAgent
from fiveaichess.utilities.endgame_utility import EndgameUtility
from fiveaichess.engines.uci_engine import UCIEngine

if __name__ == "__main__":
    # timed=True: de bot gebruikt de klok van de GUI; depth is de maximale diepte.
    # use_opening: de openingsprofielen (ticket 9); EndgameUtility: middenspel- en eindspel-evaluatie (ticket 10 en 11).
    # use_quiescence: alleen samen met opening en evaluatie gemeten als nuttig (zie docs/Documentatie.md, ticket 8).
    agent = ChessAgent(EndgameUtility(),60, depth=30, timed=True, use_opening=True, use_quiescence=True)
    UCIEngine(agent).run()
