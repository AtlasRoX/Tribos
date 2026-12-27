"""
The server of an entry. The kit starts it once per task, connects over a WebSocket within 120 seconds and sends the task.

`taskbridge` is the kit's own implementation of the protocol; the entry folder holds a copy of it.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
from pathlib import Path
from typing import Any


def prepare() -> None:
    """Where Tribos keeps its files: the code itself lies on a read-only disk."""
    os.environ.setdefault("TRIBOS_DATA_DIR", str(Path.home() / "tribos"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


async def solve(session: Any) -> str:
    from .agent import Agent
    from .model import connect
    from .toolbox import Toolbox

    bridge = importlib.import_module("taskbridge")
    toolbox = await asyncio.to_thread(Toolbox)
    for n, server in enumerate(session.mcp_servers, 1):
        label = str(server.get("name") or f"server{n}")
        try:
            count = await toolbox.add_server(bridge.MCPClient(session, server["url"], client="tribos"), label)
            await session.log(f"{label}: {count} tools")
        except Exception as exc:
            if session.cancelled.is_set():
                raise
            await session.log(f"{label} is not available: {type(exc).__name__}: {str(exc)[:300]}")
    llm, name = connect()
    return await Agent(session, llm, name, toolbox).run()


def main() -> None:
    prepare()
    importlib.import_module("taskbridge").run(solve)
