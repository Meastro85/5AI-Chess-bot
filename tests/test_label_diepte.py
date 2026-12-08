"""Ticket 13 fase 2b, stap 3: de stabiliteitsdiepte als label voor de diepte-uitvoer."""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from label_diepte import parse_args, stability_depth, todo  # noqa: E402


def test_stable_from_the_depth_where_cp_and_move_stop_changing():
    history = [(10, 80, "a"), (11, 10, "b"), (12, 25, "c"), (13, 5, "c"), (14, 0, "c"), (15, 10, "c")]
    assert stability_depth(history) == (12, 15, False)  # 12: cp 25 is binnen 30 van 10 en de zet blijft c


def test_a_move_change_just_before_the_reference_means_not_stable():
    history = [(10, 0, "a"), (11, 0, "a"), (12, 0, "b"), (13, 0, "a")]
    assert stability_depth(history) == (13, 13, True)  # alleen de referentie zelf is stabiel: nog geen rust bereikt


def test_stable_from_the_start_gives_the_first_depth():
    assert stability_depth([(8, 5, "a"), (9, 0, "a"), (10, 3, "a")]) == (8, 10, False)


def test_unstable_reference_is_flagged_and_gets_the_reference_depth():
    needed, ref, unstable = stability_depth([(8, 0, "a"), (9, 90, "b"), (10, -90, "a")])
    assert (needed, ref, unstable) == (10, 10, True)


def test_depth_ref_above_50_is_refused():
    with pytest.raises(SystemExit):
        parse_args(["--stockfish", "x", "--depth-ref", "51"])
    assert parse_args(["--stockfish", "x", "--depth-ref", "50"]).depth_ref == 50


def test_resume_skips_labelled_positions(tmp_path):
    data, out = tmp_path / "d.csv", tmp_path / "o.csv"
    data.write_text("fen,cp_wit\nA,1\nB,2\nC,3\n", encoding="utf-8")
    out.write_text("fen,diepte_nodig,diepte_ref,niet_stabiel\nB,20,30,0\n", encoding="utf-8")
    assert todo(data, out) == ["A", "C"] and todo(data, out, limit=1) == ["A"]
