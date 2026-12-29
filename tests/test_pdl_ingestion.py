"""Exercise the PDL directory layout without a running database or PDL client."""
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from seismon import models


@pytest.fixture
def feed(tmp_path, monkeypatch):
    folder = tmp_path / "ci123" / "ci" / "100"
    folder.mkdir(parents=True)
    config = {"pdlcient": {"directory": str(tmp_path)}}
    event = {
        "eventName": "ci123", "Time": datetime.now(timezone.utc).isoformat()[:-6],
        "GPS": 1, "Magnitude": 4.5, "Depth": 12, "Latitude": 35, "Longitude": -118,
    }
    earthquake = Mock()
    earthquake.query.filter_by.return_value.all.return_value = []
    session = Mock()
    monkeypatch.setattr(models, "Earthquake", earthquake)
    monkeypatch.setattr(models, "DBSession", lambda: session)
    monkeypatch.setattr(models.eqmon, "read_eqxml", Mock(return_value=event))
    monkeypatch.setattr(models.eqmon, "read_quakeml", Mock(return_value=event))
    return config, folder, session


@pytest.mark.parametrize("name", ["eqxml.xml", "quakeml.xml"])
def test_product_arriving_after_directory(feed, name):
    config, folder, session = feed
    marker = folder / "eqxml.txt"
    models.ingest_earthquakes(config, 7)
    assert not marker.exists()
    (folder / name).touch()
    models.ingest_earthquakes(config, 7)
    assert marker.read_text() == "Done"
    models.ingest_earthquakes(config, 7)
    session.commit.assert_called_once_with()


def test_vanished_directory_does_not_stop_next_product(feed, monkeypatch):
    config, folder, session = feed
    other = folder.with_name("101")
    other.mkdir()
    (other / "eqxml.xml").touch()
    glob = models.glob.glob

    def list_then_remove(pattern):
        paths = glob(pattern)
        if str(folder) in paths:
            folder.rmdir()
        return paths

    monkeypatch.setattr(models.glob, "glob", list_then_remove)
    models.ingest_earthquakes(config, 7)
    session.commit.assert_called_once_with()
    assert not folder.exists()


def test_incomplete_xml_is_retried(feed):
    from lxml.etree import XMLSyntaxError

    config, folder, session = feed
    (folder / "eqxml.xml").touch()
    reader = models.eqmon.read_eqxml
    reader.side_effect = XMLSyntaxError("partial XML", 1, 1, 1)
    models.ingest_earthquakes(config, 7)
    assert not (folder / "eqxml.txt").exists()
    reader.side_effect = None
    models.ingest_earthquakes(config, 7)
    session.commit.assert_called_once_with()


def test_commit_failure_leaves_no_marker(feed):
    config, folder, session = feed
    (folder / "eqxml.xml").touch()
    session.commit.side_effect = RuntimeError("commit failed")
    with pytest.raises(RuntimeError, match="commit failed"):
        models.ingest_earthquakes(config, 7)
    assert not (folder / "eqxml.txt").exists()


def test_removed_after_commit_is_not_recreated(feed):
    config, folder, session = feed
    product = folder / "eqxml.xml"
    product.touch()

    def remove_product():
        product.unlink()
        folder.rmdir()

    session.commit.side_effect = remove_product
    models.ingest_earthquakes(config, 7)
    session.commit.assert_called_once_with()
    assert not folder.exists()


def test_unrelated_io_errors_propagate(feed):
    config, folder, _ = feed
    (folder / "eqxml.xml").touch()
    models.eqmon.read_eqxml.side_effect = FileNotFoundError("missing travel-time table")
    with pytest.raises(FileNotFoundError, match="travel-time table"):
        models.ingest_earthquakes(config, 7)


def test_existing_event_and_repeat(feed):
    config, folder, session = feed
    (folder / "eqxml.xml").touch()
    models.Earthquake.query.filter_by.return_value.all.return_value = [object()]
    models.ingest_earthquakes(config, 7)
    models.ingest_earthquakes(config, 7)
    models.ingest_earthquakes(config, 7, repeat=True)
    assert models.eqmon.read_eqxml.call_count == 2
    session.commit.assert_not_called()



def test_disappears_during_read(feed):
    config, folder, session = feed
    product = folder / "eqxml.xml"
    product.touch()

    def remove_during_read(path, event):
        product.unlink()
        raise OSError("file disappeared")

    models.eqmon.read_eqxml.side_effect = remove_during_read
    models.ingest_earthquakes(config, 7)
    session.commit.assert_not_called()
    assert not (folder / "eqxml.txt").exists()


def test_expired_event_is_acknowledged(feed):
    config, folder, session = feed
    (folder / "eqxml.xml").touch()
    models.eqmon.read_eqxml.return_value["Time"] = "2001-01-01T00:00:00"
    models.ingest_earthquakes(config, 7)
    session.commit.assert_not_called()
    assert (folder / "eqxml.txt").read_text() == "Done"
