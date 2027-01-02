SEISMON
=======

Monitors and summarises global seismic information and its possible effect on the Laser Interferomerer Gravitational-wave Observatory (LIGO) instrumental sites

## Python support

SEISMON supports Python 3.11 through 3.15. See the
[installation guide](docs/install.rst) for system dependencies and setup.

## Watching incoming earthquake products

By default, `models.py` scans the PDL directory on startup and then waits
`sleep_time_secs` between scans. To wake it sooner when a product arrives,
install the optional dependency and enable file notifications on a configured
instance:

```sh
python -m pip install '.[watch]'
python seismon/models.py --config /path/to/config.yaml --watch
```

The observer watches the configured PDL directory recursively. Writes and
renames of `eqxml.xml` or `quakeml.xml` trigger a scan, as do directory moves.
The main thread processes the data. Multiple notifications can share a scan,
and writing `eqxml.txt` does not trigger another one. Timed scans still pick
up missed notifications. If watchdog is unavailable or the watch cannot be
started, the process logs a warning and uses polling.

An empty product directory or an incomplete XML document stays eligible for
the next scan. The `eqxml.txt` marker records a committed event, a known
event ID, or a product outside the lookback period. Existing markers are
honoured as before. A failed database commit is not acknowledged and still
raises an error.

## Running the offline tests

GitHub Actions runs the top-level `tests/` suite on pull requests and pushes
to `main` on each supported Python version. To reproduce it locally, run
these commands from the repository root in a virtual environment.

Avoid collecting the entire repository. The separate `seismon/tests/`
directory includes database administration scripts, not offline tests.

```sh
python -m pip install '.[watch]' pytest
python -m pytest tests/
```

## Related Publications
1. **Michael Coughlin et al 2017 Class. Quantum Grav. 34 044004** [10.1088/1361-6382/aa5a60](https://doi.org/10.1088/1361-6382/aa5a60)
2. **Nikhil Mukund et al 2019 Class. Quantum Grav. 36 085005** [10.1088/1361-6382/ab0d2c](https://doi.org/10.1088/1361-6382/ab0d2c)           
3. **Eyal Schwartz et al 2020 Class. Quantum Grav.  37 235007** [10.1088/1361-6382/aa5a60](https://doi.org/10.1088/1361-6382/abbc8c)
