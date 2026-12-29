"""Offline checks for the optional PDL watcher."""
from unittest.mock import Mock

import pytest

from seismon import product_watch


def test_polling_needs_no_observer(tmp_path):
    with product_watch.product_notifications(tmp_path, enabled=False) as changed:
        assert not changed.wait(0)


@pytest.fixture
def watcher(tmp_path, monkeypatch):
    observers = pytest.importorskip("watchdog.observers")
    observer = Mock()
    monkeypatch.setattr(observers, "Observer", lambda: observer)
    with product_watch.product_notifications(tmp_path, enabled=True) as changed:
        observer.start.assert_called_once_with()
        handler, directory = observer.schedule.call_args[0]
        assert directory == str(tmp_path)
        assert observer.schedule.call_args[1]["recursive"]
        yield handler, changed
    observer.stop.assert_called_once_with()
    observer.join.assert_called_once_with()


def test_notifications_are_coalesced_and_ignore_markers(watcher):
    from watchdog.events import (DirModifiedEvent, FileCreatedEvent,
                                 FileModifiedEvent, FileMovedEvent)

    handler, changed = watcher
    for event in (FileCreatedEvent("eqxml.txt"), FileModifiedEvent("quakeml.tmp"),
                  DirModifiedEvent("ci123/ci/100")):
        handler.dispatch(event)
    assert not changed.is_set()

    handler.dispatch(FileCreatedEvent("ci123/ci/100/eqxml.xml"))
    handler.dispatch(FileModifiedEvent("ci123/ci/100/eqxml.xml"))
    assert changed.is_set()
    changed.clear()
    assert not changed.wait(0)
    handler.dispatch(FileMovedEvent("x.tmp", "ci123/ci/100/quakeml.xml"))
    assert changed.is_set()


def test_moving_a_populated_directory_triggers_a_scan(watcher):
    from watchdog.events import DirMovedEvent

    handler, changed = watcher
    handler.dispatch(DirMovedEvent("staged", "ci123/ci/100"))
    assert changed.is_set()


def test_failed_observer_start_falls_back_to_polling(tmp_path, monkeypatch, caplog):
    observers = pytest.importorskip("watchdog.observers")
    observer = Mock()
    observer.start.side_effect = OSError("watch limit reached")
    monkeypatch.setattr(observers, "Observer", lambda: observer)
    with product_watch.product_notifications(tmp_path, enabled=True) as changed:
        assert not changed.wait(0)
    assert "polling" in caplog.text


def test_changes_during_scan_and_timeout(monkeypatch):
    from threading import Event
    from seismon import models

    changed = Event()
    calls = []

    def scan(**options):
        calls.append(options)
        if len(calls) == 1:
            changed.set()  # A product arrived during the initial scan.
        elif len(calls) == 3:
            raise StopIteration

    monkeypatch.setattr(models, "run_seismon", scan)
    with pytest.raises(StopIteration):
        models._run_scans(changed, 0.1, purge=True, init_db=True)
    scheduled = {"purge": True, "init_db": True}
    assert calls == [scheduled, {}, scheduled]


def test_observer_is_stopped_on_exception(tmp_path, monkeypatch):
    observers = pytest.importorskip("watchdog.observers")
    observer = Mock()
    monkeypatch.setattr(observers, "Observer", lambda: observer)
    with pytest.raises(RuntimeError, match="scan failed"):
        with product_watch.product_notifications(tmp_path, enabled=True):
            raise RuntimeError("scan failed")
    observer.stop.assert_called_once_with()
    observer.join.assert_called_once_with()
