"""Optional PDL file notifications. The main thread still owns all ingestion."""
import logging
import os
from contextlib import contextmanager
from threading import Event


def _is_product_change(event):
    if event.is_directory:
        # An entire product can be moved into the tree at once.
        return event.event_type == "moved"
    if event.event_type not in ("created", "modified", "moved", "closed"):
        return False
    path = event.dest_path if event.event_type == "moved" else event.src_path
    return os.path.basename(os.fsdecode(path)) in ("eqxml.xml", "quakeml.xml")


@contextmanager
def product_notifications(directory, enabled=False):
    """Coalesce product writes into a wake-up, falling back to timed scans."""
    changed = Event()
    if not enabled:
        yield changed
        return

    try:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer
    except ImportError:
        logging.warning("Watchdog unavailable: install seismon[watch]. Using polling.")
        yield changed
        return

    class ProductHandler(FileSystemEventHandler):
        def on_any_event(self, event):
            if _is_product_change(event):
                changed.set()

    observer = Observer()
    try:
        observer.schedule(ProductHandler(), os.fspath(directory), recursive=True)
        observer.start()
    except OSError as exc:
        observer.stop()
        logging.warning("Cannot watch %s (%s), using polling", directory, exc)
        yield changed
        return

    try:
        yield changed
    finally:
        observer.stop()
        observer.join()
