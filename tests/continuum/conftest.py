"""The real solver programs, when they are there.

Integration tests need CadQuery, Gmsh, CalculiX, ngspice or OpenFOAM. They run in the container image, or with programs
installed on this computer when TRIBOS_TEST_SOLVER_PYTHON names a Python that has CadQuery and Gmsh; the other programs
are looked for on PATH and in the folders of TRIBOS_TEST_SOLVER_PATH. Without either they are skipped.
"""

from __future__ import annotations

import os

import pytest

from tribos.continuum.runner import ContainerRunner, Limits, LocalRunner, SolverRunner

_LIMITS = Limits(timeout_s=600, memory_mb=4096, cpus=2, disk_mb=1024)
_PYTHON = os.environ.get("TRIBOS_TEST_SOLVER_PYTHON", "")
_PATH = [p for p in os.environ.get("TRIBOS_TEST_SOLVER_PATH", "").split(os.pathsep) if p]


@pytest.fixture
def solvers() -> SolverRunner:
    if _PYTHON:
        return LocalRunner(_LIMITS, python=_PYTHON, path=_PATH)
    runner = ContainerRunner(_LIMITS, "tribos-continuum:local")
    reason = runner.unavailable()
    if reason is not None:
        pytest.skip(f"the solvers are not installed: {reason}")
    return runner
