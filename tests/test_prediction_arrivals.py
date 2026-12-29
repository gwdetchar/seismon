"""Offline regressions for the arrival times persisted by the prediction service."""
from datetime import datetime
from math import degrees
from types import SimpleNamespace

import pytest
from obspy.geodetics.base import gps2dist_azimuth
from obspy.taup import TauPyModel

from seismon.models import compute_traveltimes


@pytest.mark.parametrize("lat, lon, p_name, s_name", [
    (46.6475, -119.5986, "P", "S"),  # Hanford
    (30.4986, -90.7483, "P", "S"),   # Livingston
    (55.2, -157.75, "p", "s"),       # Local upgoing arrivals
    (-55.0, 20.0, "PKIKP", "SKIKS"),  # Near the antipode
])
def test_first_body_wave_times(lat, lon, p_name, s_name):
    # Origin in xml/ak10885303-1070469866_eqxml.xml
    quake = SimpleNamespace(lat=55.1867, lon=-157.8347, depth=13.1,
                            date=datetime(2013, 12, 7, 16, 44, 10))
    site = SimpleNamespace(lat=lat, lon=lon)
    distance, p, s, r2, r35, r5 = compute_traveltimes(quake, site)
    metres = gps2dist_azimuth(quake.lat, quake.lon, lat, lon)[0]
    delta = degrees(metres / 6370000)
    assert distance == pytest.approx(metres / 1000)

    model = TauPyModel(model="iasp91")
    for name, arrival in [(p_name, p), (s_name, s)]:
        expected = model.get_travel_times(quake.depth, delta, phase_list=[name])
        assert (arrival - quake.date).total_seconds() == pytest.approx(
            expected[0].time, abs=0.001
        )

    for velocity, arrival in [(2.0, r2), (3.5, r35), (5.0, r5)]:
        assert (arrival - quake.date).total_seconds() == pytest.approx(
            distance / velocity, abs=0.001
        )


def test_missing_family_does_not_turn_a_depth_phase_into_s(monkeypatch):
    from seismon import models

    # A partial response must not fabricate an S time from a depth phase.
    arrivals = [SimpleNamespace(name="P", time=300),
                SimpleNamespace(name="sP", time=305)]
    model = SimpleNamespace(get_travel_times=lambda **kwargs: arrivals)
    monkeypatch.setattr(models, "TauPyModel", lambda **kwargs: model)
    quake = SimpleNamespace(lat=0, lon=25, depth=10, date=datetime(2020, 1, 1))
    with pytest.raises(ValueError, match="No P or S arrival"):
        compute_traveltimes(quake, SimpleNamespace(lat=0, lon=0))
