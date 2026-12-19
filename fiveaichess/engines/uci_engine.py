import time
from pathlib import Path

import chess

from fiveaichess.agents.agent import Agent
from fiveaichess.engines.diepte_log import DepthLog, source_of
from fiveaichess.heuristics import config as heuristics_config
from fiveaichess.match.wedstrijd import game_phase


class UCIEngine():

    option_definitions: dict[str, dict[str, any]] = {}
    
    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.option_definitions = getattr(agent, 'option_definitions', self.option_definitions)
        # De tegenstander kan de GUI niet doorgeven via het protocol, tenzij ze 'UCI_Opponent' stuurt; 'Tegenstander' is vrije
        # tekst die je zelf in de engine-opties invult. Beide komen in het logboek (zie fiveaichess/engines/diepte_log.py).
        self.option_definitions = {**self.option_definitions,
                                   'Tegenstander': {'type': 'string', 'default': '<empty>'},
                                   'UCI_Opponent': {'type': 'string', 'default': '<empty>'}}
        self._opponents = {'Tegenstander': '', 'UCI_Opponent': ''}
        self.depth_log = DepthLog()  # zoekdiepte per zet, voor later (zie fiveaichess/engines/diepte_log.py)
        self.options = {
            name: definition['default']
            for name, definition in self.option_definitions.items()
            if 'default' in definition
        }
        
    def run(self):
        board = chess.Board()

        # continuously receive commands and process them
        while True:
            input_val = input().split(' ')

            match input_val:

                case ['uci']:
                    print(f'id name {self._id_name()}')
                    print(f'id author {self.agent.author}')
                    self.declare_options()
                    print('uciok')

                case ['setoption', 'name', name]:
                    self._remember_opponent(name, '')
                    if name in self.option_definitions:
                        definition = self.option_definitions[name]
                        match definition['type']:
                            case 'button':
                                self.options[name] = True
                                self._notify_option(name, True)
                            case _:
                                self.options[name] = definition['default']
                                self._notify_option(name, self.options[name])

                case ['setoption', 'name', name, 'value', *value_parts]:
                    value = ' '.join(value_parts)  # ook waarden met spaties (bv. UCI_Opponent)
                    self._remember_opponent(name, value)
                    if name in self.option_definitions:
                        definition = self.option_definitions[name]
                        match definition['type']:
                            case 'spin':
                                value = int(value)
                            case 'check':
                                value = bool(value == 'true')
                            case 'string':
                                pass
                            case 'combo':
                                pass
                    self.options[name] = value
                    self._notify_option(name, value)

                case ['isready']:
                    print('readyok')

                case ['ucinewgame']:
                    if board.is_game_over(claim_draw=True):
                        self._finish_game(board.result(claim_draw=True))
                    else:
                        self._finish_game(None)
                    board = chess.Board()

                case ['position', *position_args]:
                    board = self._parse_position(position_args)
                    self._finish_if_game_over(board)

                case ['go', *args]:
                    it = iter(args)
                    known_keys = {'wtime', 'btime', 'winc', 'binc', 'movestogo', 'depth', 'nodes', 'mate', 'movetime'}
                    constraints = {key: int(next(it)) for key in it if key in known_keys}
                    t0 = time.perf_counter()
                    move = self.agent.calculate_move(board, constraints)
                    self._report(board, move, constraints, time.perf_counter() - t0)
                    print(f'bestmove {move}')

                case ['gameover', result]:
                    self._finish_game(result)

                case ['quit']:
                    break

    def _id_name(self) -> str:
        files = [f for f in (heuristics_config.MG_NNUE_FILE, heuristics_config.MG_WEIGHTS_FILE, heuristics_config.MG_CORRECTION_FILE, heuristics_config.MG_CNN_FILE) if f]
        return f'{self.agent.name}' + (f' ({" + ".join(Path(f).stem for f in files)})' if files else '')

    def _remember_opponent(self, name: str, value: str) -> None:
        if name in self._opponents:
            self._opponents[name] = '' if value in ('', '<empty>') else value

    def _opponent_name(self) -> str:
        """Handmatig ingevulde 'Tegenstander' gaat voor; anders 'UCI_Opponent' (formaat: titel elo computer|human naam)."""
        if self._opponents['Tegenstander']:
            return self._opponents['Tegenstander']
        parts = self._opponents['UCI_Opponent'].split()
        if len(parts) >= 4:
            elo = f' (elo {parts[1]})' if parts[1].isdigit() else ''
            return ' '.join(parts[3:]) + elo
        return self._opponents['UCI_Opponent']

    def _report(self, board: chess.Board, move: chess.Move, constraints: dict, elapsed: float) -> None:
        """Meld de diepte aan de GUI (info-regels vóór bestmove) en noteer ze in het logboek."""
        depth = getattr(self.agent, 'last_depth', 0)
        if not depth:
            return
        print(f'info depth {depth} nodes {getattr(self.agent, "nodes", 0)} time {int(elapsed * 1000)} pv {move}')
        print(f'info string {game_phase(board)}, diepte {depth}, bron {source_of(self.agent)}', flush=True)
        self.depth_log.log(board, move, self.agent, constraints, elapsed, self._opponent_name(), self._id_name())

    def _notify_option(self, name: str, value: object) -> None:
        set_option = getattr(self.agent, 'set_option', None)
        if callable(set_option):
            set_option(name, value)

    def _finish_game(self, result: str | None) -> None:
        finish_game = getattr(self.agent, 'finish_game', None)
        if callable(finish_game):
            finish_game(result)

    def _finish_if_game_over(self, board: chess.Board) -> None:
        if board.is_game_over(claim_draw=True):
            self._finish_game(board.result(claim_draw=True))

    @staticmethod
    def _parse_position(position_args: list[str]) -> chess.Board:
        if position_args and position_args[0] == 'startpos':
            board = chess.Board()
            remaining_args = position_args[1:]
        elif position_args and position_args[0] == 'fen':
            fen_and_moves = position_args[1:]
            moves_index = (
                fen_and_moves.index('moves')
                if 'moves' in fen_and_moves
                else len(fen_and_moves)
            )
            fen_fields = fen_and_moves[:moves_index]
            if len(fen_fields) != 6:
                raise ValueError("A UCI FEN position must contain six FEN fields")
            board = chess.Board(' '.join(fen_fields))
            remaining_args = fen_and_moves[moves_index:]
        else:
            raise ValueError("UCI position must start with 'startpos' or 'fen'")

        if remaining_args:
            if remaining_args[0] != 'moves':
                raise ValueError("Expected 'moves' after the UCI starting position")
            for move in remaining_args[1:]:
                board.push_uci(move)

        return board

    def declare_options(self):
        for o_name, definition in self.option_definitions.items():
            o_type = definition['type']
            declaration = f"option name {o_name} type {o_type}"
            if 'default' in definition:
                o_default = definition['default']
                declaration += f" default {o_default}"
            match o_type:
                case 'spin':
                    o_min = definition['min']
                    o_max = definition['max']
                    declaration += f" min {o_min} max {o_max}"
                case 'check':
                    pass
                case 'string':
                    pass
                case 'combo':
                    o_vars = definition['vars']
                    for o_var in o_vars.spit(' '):
                        declaration += f" var {o_var}"
                case 'button':
                    pass
            print(declaration)