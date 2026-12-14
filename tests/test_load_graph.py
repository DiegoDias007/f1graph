import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from load_graph import build_passagens_and_teammates, classify_status  # noqa: E402


def test_classify_status_distinguishes_started_and_non_started() -> None:
    assert classify_status("1", "") == ("FINISHED", True, "Completou")
    assert classify_status("DNQ", "") == ("DNQ", False, "DNQ")
    assert classify_status("DNS", "Engine") == ("DNS", False, "DNS (Engine)")
    assert classify_status("DNF", "Gearbox") == ("DNF", True, "DNF (Gearbox)")
    assert classify_status("NC", "") == ("NC", True, "NC")
    assert classify_status("DSQ", "") == ("DSQ", True, "DSQ")


def test_passagens_split_discontinuous_stints_and_link_teammates() -> None:
    appearances = {
        ("driver-a", 2016): [
            (1, 101, "team-x"),
            (2, 102, "team-x"),
            (3, 103, "team-y"),
            (4, 104, "team-x"),
        ],
        ("driver-b", 2016): [
            (1, 101, "team-x"),
            (2, 102, "team-x"),
            (4, 104, "team-x"),
        ],
    }
    race_team_drivers = {
        (101, "team-x"): {"driver-a", "driver-b"},
        (102, "team-x"): {"driver-a", "driver-b"},
        (103, "team-y"): {"driver-a"},
        (104, "team-x"): {"driver-a", "driver-b"},
    }
    race_meta = {101: (2016, 1), 102: (2016, 2), 103: (2016, 3), 104: (2016, 4)}

    passagens, teammates = build_passagens_and_teammates(appearances, race_team_drivers, race_meta)
    by_id = {p["id"]: p for p in passagens}

    assert set(by_id) == {
        "2016:driver-a:team-x:1",
        "2016:driver-a:team-y:1",
        "2016:driver-a:team-x:2",
        "2016:driver-b:team-x:1",
    }
    assert by_id["2016:driver-a:team-x:1"]["etapa_inicio"] == 1
    assert by_id["2016:driver-a:team-x:1"]["etapa_fim"] == 2
    assert by_id["2016:driver-a:team-x:2"]["etapa_inicio"] == 4
    assert by_id["2016:driver-a:team-x:2"]["etapa_fim"] == 4

    assert len(teammates) == 2
    pairs = {(t["p1_id"], t["p2_id"]): t["corridas"] for t in teammates}
    assert pairs[("2016:driver-a:team-x:1", "2016:driver-b:team-x:1")] == 2
    assert pairs[("2016:driver-a:team-x:2", "2016:driver-b:team-x:1")] == 1
