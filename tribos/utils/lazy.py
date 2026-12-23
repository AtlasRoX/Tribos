"""Package re-exports that load on first use (PEP 562), so importing one light submodule does not load the heavy ones.

    if TYPE_CHECKING:
        from .engine import Engine          # what type checkers and editors read
    __getattr__, __dir__ = lazy_exports(__name__, {"engine": ("Engine",)})

`from package import Engine`, `package.Engine` and `package.engine` work as with an eager `__init__`. The value is read
from its module each time, not copied: a test's temporary replacement there can never stay behind here.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any


def lazy_exports(
    package: str, modules: Mapping[str, Sequence[str]]
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """The `__getattr__` and `__dir__` of a package whose names live in `modules` (submodule -> exported names)."""
    home = {name: module for module, names in modules.items() for name in names}

    def __getattr__(name: str) -> Any:
        if name in modules:
            return importlib.import_module(f"{package}.{name}")
        if name not in home:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        return getattr(importlib.import_module(f"{package}.{home[name]}"), name)

    def __dir__() -> list[str]:
        return sorted({*vars(sys.modules[package]), *modules, *home})

    return __getattr__, __dir__
