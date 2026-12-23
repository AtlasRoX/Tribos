"""Dynamis: numerics, dynamical systems, ODE simulation, and optimization package."""

from typing import TYPE_CHECKING

from ..utils.lazy import lazy_exports

if TYPE_CHECKING:
    from .engine import (
        ODE_PRESETS,
        DynamisEngine,
        DynamisSimulationEngine,
        dynamis_equilibrium,
        dynamis_fit_parameters,
        dynamis_optimize,
        dynamis_parameter_scan,
        dynamis_root_find,
        dynamis_simulate_ode,
    )
    from .schemas import (
        DynamisEquilibriumInput,
        DynamisFitParametersInput,
        DynamisOptimizeInput,
        DynamisParameterScanInput,
        DynamisRootFindInput,
        DynamisSimulateOdeInput,
    )

__getattr__, __dir__ = lazy_exports(__name__, {
    "engine": (
        "ODE_PRESETS", "DynamisEngine", "DynamisSimulationEngine", "dynamis_equilibrium", "dynamis_fit_parameters",
        "dynamis_optimize", "dynamis_parameter_scan", "dynamis_root_find", "dynamis_simulate_ode",
    ),
    "schemas": (
        "DynamisEquilibriumInput", "DynamisFitParametersInput", "DynamisOptimizeInput", "DynamisParameterScanInput",
        "DynamisRootFindInput", "DynamisSimulateOdeInput",
    ),
})

__all__ = [
    "DynamisEngine",
    "DynamisEquilibriumInput",
    "DynamisFitParametersInput",
    "DynamisOptimizeInput",
    "DynamisParameterScanInput",
    "DynamisRootFindInput",
    "DynamisSimulateOdeInput",
    "DynamisSimulationEngine",
    "ODE_PRESETS",
    "dynamis_equilibrium",
    "dynamis_fit_parameters",
    "dynamis_optimize",
    "dynamis_parameter_scan",
    "dynamis_root_find",
    "dynamis_simulate_ode",
]
