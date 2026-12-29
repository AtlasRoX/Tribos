"""Results as JSON that a browser can read.

Python writes NaN and Infinity as bare words. They are not JSON: the browser drops the whole event, and with it a
finished answer. Tools also return NumPy values and dictionaries whose keys are not text.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any


def _key(key: Any) -> str:
    if isinstance(key, str):
        return key
    # The spelling json itself uses for these: true, null, 1.
    return json.dumps(key) if key is None or type(key) in (bool, int, float) else str(key)


def plain(value: Any) -> Any:
    """The value in the types JSON has. A number that is not finite becomes None; an unknown object becomes its text."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {_key(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain(v) for v in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):  # NumPy scalar or array
        found = tolist()
        return plain(found) if type(found) is not type(value) else str(value)
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        return isoformat()
    return str(value)


def dumps(value: Any) -> str:
    """The JSON text of the value. Only a value that plain JSON cannot hold is converted first."""
    try:
        return json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        return json.dumps(plain(value), allow_nan=False)


__all__ = ["dumps", "plain"]
