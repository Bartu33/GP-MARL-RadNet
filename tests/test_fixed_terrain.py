"""Comparisons and training run on one fixed terrain: 'auto' is resolved once."""
import pytest

from src.core.scenario import load_scenario
from src.services import simulation_service as sim


def test_forced_source_and_auto_resolution(monkeypatch):
    sc = load_scenario("nominal")
    assert sc["terrain"]["source"] == "auto"
    fixed, src = sim.fix_terrain(sc, "procedural")
    assert src == "procedural" and fixed["terrain"]["source"] == "procedural"
    assert sc["terrain"]["source"] == "auto"                       # the input is not modified
    from src.core import terrain as T

    def offline(*a, **k):
        raise OSError("offline")

    monkeypatch.setattr(T.Terrain, "from_tiles", classmethod(lambda cls, *a, **k: offline()))
    assert sim.fix_terrain(sc)[1] == "procedural"                  # auto, tiles unavailable
    monkeypatch.setattr(T.Terrain, "from_tiles", classmethod(lambda cls, *a, **k: T.Terrain.flat()))
    assert sim.fix_terrain(sc)[1] == "tiles"                       # auto, tiles load
    assert sim.fix_terrain("nominal", "flat")[1] == "flat"         # scenario by name
    with pytest.raises(ValueError):
        sim.fix_terrain(sc, "auto")


def test_compare_policies_uses_one_terrain_and_reports_it():
    sc = load_scenario("nominal")
    sc["duration_s"] = 5
    df = sim.compare_policies(sc, ["fixed_scan", "central_greedy"], seeds=[0, 1], classifier=None,
                              terrain="procedural")
    assert set(df["terrain"]) == {"procedural"} and df.attrs["terrain_source"] == "procedural"
    assert len(df) == 4
