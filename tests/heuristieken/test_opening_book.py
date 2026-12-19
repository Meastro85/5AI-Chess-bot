"""Meetlat voor spec 19: 12 hoofdlijnen (MCO-15 en standaardtheorie), gemeten vanuit de kant die het profiel bezit.

De bot beoordeelt `opening_end` alleen aan zet met de eigen kleur; hier hetzelfde. Zet 1 = halfzetten 0 en 1.
Beginmeting vóór spec 19 (beide kanten door elkaar): gemiddeld einde zet 6,7.
"""
import chess
import pytest

import fiveaichess.heuristics.opening as opening

BOOK_LINES = {
    "Italiaans rustig": ("W", "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3 d6 O-O O-O Re1 a6 Bb3 Ba7 h3 h6 Nbd2 Re8"),
    "Caro-Kann hoofdlijn": ("B", "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5 Ng3 Bg6 h4 h6 Nf3 Nd7 h5 Bh7 Bd3 Bxd3 Qxd3 e6 Bf4 Ngf6 O-O-O Be7"),
    "Frans klassiek": ("B", "e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7 e5 Nfd7 Bxe7 Qxe7 f4 O-O Nf3 c5 Qd2 Nc6 O-O-O a6"),
    "Frans Steinitz/Advance": ("B", "e4 e6 d4 d5 e5 c5 c3 Nc6 Nf3 Qb6 Be2 cxd4 cxd4 Nge7 Nc3 Nf5 Na4 Qa5+ Bd2 Qxa4"),
    "Siciliaans Najdorf": ("B", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be3 e5 Nb3 Be6 f3 Be7 Qd2 O-O O-O-O Nbd7"),
    "Siciliaans gesloten": ("B", "e4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7 d3 d6 Be3 e6 Qd2 Nge7 Nf3 O-O O-O Nd4"),
    "c3 Alapin": ("W", "e4 c5 c3 Nf6 e5 Nd5 d4 cxd4 Nf3 Nc6 cxd4 d6 Bc4 Nb6 Bb5 dxe5 Nxe5 Bd7"),
    "QGD orthodox": ("B", "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3 Nbd7 Rc1 c6 Bd3 dxc4 Bxc4 Nd5 Bxe7 Qxe7 O-O N5f6"),
    "Catalaans": ("W", "d4 Nf6 c4 e6 g3 d5 Bg2 Be7 Nf3 O-O O-O dxc4 Qc2 a6 Qxc4 b5 Qc2 Bb7 Bd2 Be4 Qc1 Bxb1"),
    "Koningsindisch klassiek": ("B", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5 O-O Nc6 d5 Ne7 Ne1 Nd7 Be3 f5"),
    "Engels (omgekeerd Sic.)": ("W", "c4 e5 Nc3 Nf6 Nf3 Nc6 g3 d5 cxd5 Nxd5 Bg2 Nb6 O-O Be7 a3 O-O b4 f5"),
    "Londen": ("W", "d4 d5 Bf4 Nf6 e3 c5 c3 Nc6 Nd2 e6 Ngf3 Bd6 Bg3 O-O Bd3 b6 Ne5 Bb7 O-O Qe7"),
    # spec 20, bijlage B: de witte kant (of zwart Frans) tegen de structuren zonder eigen profiel
    "Alapin kolom 1": ("W", "e4 c5 c3 Nf6 e5 Nd5 d4 cxd4 Nf3 Nc6 Bc4 Nb6 Bb3 d5 exd6 Qxd6 O-O Be6 Na3"),
    "Open Siciliaans 6.Be2": ("W", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be2 e5 Nb3 Be7 O-O O-O Be3 Be6 f4 Qc7"),
    "Frans Winawer": ("B", "e4 e6 d4 d5 Nc3 Bb4 e5 c5 a3 Bxc3+ bxc3 Ne7 Nf3 Qc7 a4 Nbc6 Bd3 Bd7 O-O c4 Be2 Ng6"),
    "Frans Advance (wit)": ("W", "e4 e6 d4 d5 e5 c5 c3 Nc6 Nf3 Qb6 Be2 cxd4 cxd4 Nge7 Nc3 Nf5 Na4 Qa5+ Bd2 Qxa4"),
    "Caro-Kann klassiek (wit)": ("W", "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5 Ng3 Bg6 h4 h6 Nf3 Nd7 h5 Bh7 Bd3 Bxd3 Qxd3 e6 Bf4 Ngf6 O-O-O Be7"),
    "Frans klassiek (wit)": ("W", "e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7 e5 Nfd7 Bxe7 Qxe7 f4 O-O Nf3 c5 Qd2 Nc6 O-O-O a6"),
    "Najdorf Engelse aanval": ("W", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Be3 e5 Nb3 Be6 f3 Be7 Qd2 O-O O-O-O Nbd7"),
    "KID klassiek (wit)": ("W", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5 O-O Nc6 d5 Ne7 Ne1 Nd7 Be3 f5"),
    "Engels Vier Paarden g3": ("W", "c4 e5 Nc3 Nf6 Nf3 Nc6 g3 Bb4 Bg2 O-O O-O e4 Ng5 Bxc3 dxc3 Re8 Nh3"),
    "Engels gesloten": ("W", "c4 e5 Nc3 Nc6 g3 g6 Bg2 Bg7 d3 d6 Rb1 Nge7 b4 O-O Nf3 f5"),
}


def measure(sans: str, color: bool):
    board, end, ranks = chess.Board(), None, []
    moves = sans.split()
    for i, san in enumerate(moves):
        move = board.parse_san(san)  # ook een legaliteitscontrole van de lijn
        if board.turn == color:
            trigger = opening.opening_end(board)
            if trigger and end is None:
                end = (i // 2 + 1, trigger)
            if not trigger and i >= 10:  # fase 2: vanaf zet 6
                order = [m for m, _ in opening.rank_moves(board)]
                ranks.append(order.index(move) + 1)
        board.push(move)
    return end or (len(moves) // 2 + 1, None), ranks


RESULTS = {name: measure(line, chess.WHITE if side == "W" else chess.BLACK) for name, (side, line) in BOOK_LINES.items()}


def test_book_lines_are_legal():
    assert len(RESULTS) == 22


def test_average_opening_length_on_book_lines():
    average = sum(end[0] for end, _ in RESULTS.values()) / len(RESULTS)
    assert average >= 7.4, average  # gemeten 7,5 over 22 lijnen (spec 19: 7,9 over 12; doel 8,0 niet gehaald: D op ...Pf6-aanvallen door e5)


def test_new_spec20_lines_average():
    ends = [e[0] for name, (e, _) in list(RESULTS.items())[12:]]
    assert sum(ends) / len(ends) >= 6.8, ends  # gemeten 7,0; vóór spec 20: 5,4


def test_no_book_line_ends_before_move_4():
    assert min(end[0] for end, _ in RESULTS.values()) >= 4  # Alapin 3.e5 valt een paard aan: echte spanning (D)


@pytest.mark.parametrize("name, minimum", [("Italiaans rustig", 10), ("Londen", 10), ("Catalaans", 9), ("Koningsindisch klassiek", 8), ("Caro-Kann hoofdlijn", 8),
                                           ("Najdorf Engelse aanval", 7), ("Caro-Kann klassiek (wit)", 8), ("KID klassiek (wit)", 8), ("Open Siciliaans 6.Be2", 7)])
def test_profile_owner_stays_in_the_opening(name, minimum):
    assert RESULTS[name][0][0] >= minimum


def test_book_moves_in_phase_two_are_often_in_the_top_three():
    ranks = [r for _, rs in RESULTS.values() for r in rs]
    assert sum(r <= 3 for r in ranks) / len(ranks) >= 0.4, ranks  # gemeten 12 van 26
