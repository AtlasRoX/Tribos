"""Telling a failure of the model service from a failure of the research."""

from __future__ import annotations

import re
from typing import Any

_OUTAGE_RE = re.compile(r"APIConnectionError|Connection error|ConnectError|ConnectTimeout|ReadTimeout|"
                        r"RemoteProtocolError|RateLimit|ServiceUnavailable|InternalServerError|EmptyReply|"
                        r"model service was unreachable", re.I)


def is_provider_outage(error: Any) -> bool:
    """A failure caused by the model service (unreachable, timed out, overloaded), not by the research itself."""
    return bool(error) and bool(_OUTAGE_RE.search(str(error)))


__all__ = ["is_provider_outage"]
