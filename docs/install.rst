Installing SEISMON
==================

Use Python 3.11 through 3.15. The repository's ``environment.yml`` is a
snapshot of a legacy deployment. For a new installation, create a virtual
environment with a supported interpreter.

Building ``psycopg2`` requires PostgreSQL development headers and
``pg_config``. If wheels are unavailable for your platform or Python
version, you may also need a C compiler, ``pkg-config`` and HDF5 development
headers for the scientific dependencies.

On Ubuntu, install the system dependencies first:

.. code-block:: bash

    sudo apt-get update
    sudo apt-get install -y libpq-dev libhdf5-dev pkg-config

Then install SEISMON from the repository:

.. code-block:: bash

    git clone https://github.com/gwdetchar/seismon.git
    cd seismon
    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install .

To enable file notifications, use ``python -m pip install '.[watch]'``
instead.

Additional dependencies
-----------------------

Some detector-specific workflows also require:

* `glue <https://www.lsc-group.phys.uwm.edu/daswg/projects/glue.html>`_
* `lal <https://www.lsc-group.phys.uwm.edu/daswg/projects/lalsuite.html>`_ and `lalframe <https://www.lsc-group.phys.uwm.edu/daswg/projects/lalsuite.html>`_ (same URL)
* `NDS2 <https://www.lsc-group.phys.uwm.edu/daswg/projects/nds-client.html>`_ (including SWIG-wrappings for python)

