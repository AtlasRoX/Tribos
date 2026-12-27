"""
The tools that are looked up, not listed: Tribos's own calculators, which run beside the server, and the applications of
the task (mail, documents, CAD), which are MCP servers in its container and can have hundreds of tools. The model searches
both with one query and calls both the same way.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from ...agentic.engineering_loop import _compact
from ...agentic.tool_retrieval import rank_tools, tool_card
from ...tools.registry import AdapterType, ToolUniverseEntry, get_tool_registry
from ...tools.tool_input import ToolInput

# Calculators only. Left out: what needs the internet, a solver image, an attached dataset or a second model, and what
# runs code (the task container has a shell for that).
ENGINE_TOOLS = (
    "physis_engineering_calc", "physis_list_calculators", "physis_fluid_properties", "physis_units", "physis_constants",
    "physis_propagate_uncertainty", "substrate_material_lookup", "substrate_standards_check", "substrate_cae_review",
    "axiom_solve", "axiom_nsolve", "axiom_optimize", "axiom_linalg", "axiom_calculus", "axiom_dsolve", "axiom_nintegrate",
    "axiom_interval_verify", "axiom_precision_check", "axiom_probability", "calcula_statistics",
    "calcula_distribution_tests", "dynamis_simulate_ode", "dynamis_solve_pde", "dynamis_optimize", "dynamis_root_find",
    "dynamis_fit_parameters", "dynamis_parameter_scan", "dynamis_monte_carlo_integrate",
)
CARD_CHARS = 2500
NAMES_CHARS = 4000


def _app_entry(name: str, tool: dict[str, Any]) -> ToolUniverseEntry:
    """An application tool in the form the search ranks; its real input schema is shown on the card."""
    properties = tool["inputSchema"].get("properties")
    return ToolUniverseEntry(name=name, description=tool["description"], domain="task", input_schema=ToolInput,
                             adapter_type=AdapterType.REMOTE_MCP, tags=list(properties) if isinstance(properties, dict) else [])


class Toolbox:
    def __init__(self, registry: Any | None = None) -> None:
        self.registry = registry if registry is not None else get_tool_registry()
        self.entries: list[ToolUniverseEntry] = [e for n in ENGINE_TOOLS if (e := self.registry.get_entry(n)) is not None]
        self.apps: dict[str, tuple[Any, dict[str, Any]]] = {}

    async def add_server(self, client: Any, label: str) -> int:
        """Connect one MCP server of the task (taskbridge.MCPClient); how many tools it brought."""
        await client.initialize()
        tools: list[dict[str, Any]] = await client.list_tools()
        taken = {e.name for e in self.entries}
        for tool in tools:
            name = tool["name"] if tool["name"] not in taken else f"{label}.{tool['name']}"
            taken.add(name)
            self.apps[name] = (client, tool)
            self.entries.append(_app_entry(name, tool))
        return len(tools)

    def names(self) -> str:
        """For the system prompt: the application tools by name, as many as fit."""
        text = ", ".join(self.apps)
        return text if len(text) <= NAMES_CHARS else text[:NAMES_CHARS].rsplit(",", 1)[0] + ", ..."

    def card(self, entry: ToolUniverseEntry) -> str:
        if entry.name in self.apps:
            tool = self.apps[entry.name][1]
            card: dict[str, Any] = {"name": entry.name, "description": tool["description"][:800], "args": tool["inputSchema"]}
        else:
            card = tool_card(entry)
        text = json.dumps(card, ensure_ascii=False, default=str)
        return text if len(text) <= CARD_CHARS else text[:CARD_CHARS] + " ...(cut)"

    def find(self, query: str, k: int = 6) -> str:
        ranked = [e for e, _score in rank_tools(self.registry, query, self.entries)]
        # The calculators' long descriptions must not push out the application the model asks for, or the other way round.
        apps = [e for e in ranked if e.name in self.apps][:k]
        engine = [e for e in ranked if e.name not in self.apps][:3 if apps else k]
        return "\n".join(self.card(e) for e in [*apps, *engine])

    async def call(self, name: str, args: dict[str, Any]) -> tuple[str, list[str]]:
        """(what the tool returned as text, images as base64 PNG or JPEG data addresses)."""
        if name in self.apps:
            client, tool = self.apps[name]
            return _app_result(await client.call_tool(tool["name"], args))
        if name not in ENGINE_TOOLS or self.registry.get_entry(name) is None:
            return f"error: there is no tool named {name!r}; look it up with find_tools", []
        result = await self.registry.execute(name, **args, _repair_arguments=True)
        if not result.success:
            return f"error: {result.error}", []
        return json.dumps(_compact(result.data), ensure_ascii=False, default=str), []


def _app_result(result: dict[str, Any]) -> tuple[str, list[str]]:
    content = result.get("content")
    blocks: Sequence[Any] = content if isinstance(content, list) else []
    texts, images = [], []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "image" and block.get("data"):
            images.append(f"data:{block.get('mimeType') or 'image/png'};base64,{block['data']}")
        elif "text" in block:
            texts.append(str(block["text"]))
        else:
            texts.append(json.dumps(block, ensure_ascii=False, default=str))
    if not texts and result.get("structuredContent") is not None:
        texts.append(json.dumps(result["structuredContent"], ensure_ascii=False, default=str))
    text = "\n".join(texts) or ("(an image, shown below)" if images else "(empty result)")
    return (f"error: {text}" if result.get("isError") else text), images
