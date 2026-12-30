"""
Extension module for Calcula (sandboxed Python computation and dataset analysis).
Registers `calcula_run_python`, `calcula_describe_dataset`, and the legacy alias `analysis_run_python`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import secrets
from typing import Any

from pydantic import Field, field_validator

from tribos.tools.tool_input import ToolInput

TOOL_NAME = "analysis_run_python"
CALCULA_RUN_TOOL = "calcula_run_python"
CALCULA_DESCRIBE_TOOL = "calcula_describe_dataset"


MAX_CODE_CHARS = 20000
MAX_INPUT_DATA_CHARS = 2_000_000


class AnalysisRunInput(ToolInput):
    # A script longer than this almost always carries pasted data; data goes through `inputs` instead.
    code: str = Field(..., min_length=1, max_length=MAX_CODE_CHARS, description="Python computation or analysis code; set `result` to the answer values. Do not paste data into the code: pass earlier results through `inputs`")
    dataset_ids: list[str] = Field(default_factory=list, max_length=5, description="Optional attached dataset ids (ds_...) the code reads")
    timeout_s: int = Field(default=60, ge=5, le=110)
    inputs: dict[str, Any] | None = Field(default=None, description="JSON values the code reads as the variable `inputs` (e.g. {\"sim\": \"$n2.time_series\"}); use it for earlier results instead of pasting numbers into the code")

    @field_validator("inputs")
    @classmethod
    def _inputs_size(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return value
        size = len(json.dumps(value, default=str))
        if size > MAX_INPUT_DATA_CHARS:
            raise ValueError(f"inputs are {size} characters of JSON; the limit is {MAX_INPUT_DATA_CHARS}")
        return value

    @field_validator("dataset_ids")
    @classmethod
    def _ids(cls, value: list[str]) -> list[str]:
        from tribos.agentic.sandbox import DATASET_ID_RE

        bad = [v for v in value if not DATASET_ID_RE.match(str(v))]
        if bad:
            raise ValueError(f"dataset ids must look like ds_<12 hex>: {bad[:3]}")
        return value


class CalculaDescribeDatasetInput(ToolInput):
    dataset_id: str = Field(..., description="Attached dataset id (ds_<12 hex>) to inspect and summarize")

    @field_validator("dataset_id")
    @classmethod
    def _id(cls, value: str) -> str:
        from tribos.agentic.sandbox import DATASET_ID_RE

        if not DATASET_ID_RE.match(str(value)):
            raise ValueError(f"dataset_id must look like ds_<12 hex>: {value!r}")
        return str(value)


def _prepare_run(
    tool_name: str, code: str, dataset_ids: list[str] | None, timeout_s: int, data: dict[str, Any] | None
) -> tuple[Any, list[Any], Any]:
    """(the job, its dataset inputs, None), or (None, [], the tool result that says why the code may not run)."""
    from tribos.agentic.sandbox import (
        current_scope,
        resolve_inputs,
        sandbox_enabled,
        sandbox_memory_mb,
        sandbox_timeout_s,
    )
    from tribos.scientific.worker import ExecutionJobRequest
    from tribos.tools.registry import ErrorType, ToolResult

    if not sandbox_enabled():
        return None, [], ToolResult(
            success=False,
            tool_name=tool_name,
            data={"status": "disabled"},
            error="Code execution is disabled on this server (set TRIBOS_SANDBOX=on to enable it).",
            error_type=ErrorType.VALIDATION_ERROR,
        )
    scope = current_scope()
    inputs, errors = resolve_inputs(scope, dataset_ids or [])
    if errors:
        return None, [], ToolResult(
            success=False,
            tool_name=tool_name,
            data={"status": "error", "errors": errors},
            error="; ".join(errors)[:400],
            error_type=ErrorType.DATASET_REQUIRED,
        )

    if scope and scope.user_id:
        user_id = scope.user_id
        project_id = scope.project_id or "default_project"
        task_id = scope.task_id or tool_name
        run_id = scope.run_id or f"run_{secrets.token_hex(4)}"
    else:
        auth_mode = os.getenv("TRIBOS_AUTH_MODE", "").strip().lower()
        user_id = "local_dev_user" if auth_mode == "disabled" else "anonymous"
        project_id = "default_project"
        task_id = tool_name
        run_id = f"run_{secrets.token_hex(4)}"

    input_files = {i.name: i.path for i in inputs}
    for i in inputs:
        ext = os.path.splitext(i.name)[1]
        id_name = f"{i.dataset_id}{ext}"
        if id_name not in input_files:
            input_files[id_name] = i.path
    input_art_ids = [i.dataset_id for i in inputs]

    job_req = ExecutionJobRequest(
        code=code,
        user_id=user_id,
        project_id=project_id,
        task_id=task_id,
        run_id=run_id,
        input_artifact_ids=input_art_ids,
        input_files=input_files,
        parameters=data or {},
        timeout_s=min(float(timeout_s), float(sandbox_timeout_s())),
        memory_mb=sandbox_memory_mb(),
        allow_repair=True,
    )
    return job_req, inputs, None


def _tool_result(tool_name: str, code: str, dataset_ids: list[str] | None, data: dict[str, Any] | None,
                 inputs: list[Any], job_res: Any) -> Any:
    from tribos.tools.registry import ErrorType, ToolResult

    data_key = json.dumps(data, sort_keys=True, default=str) if data is not None else ""
    digest = hashlib.sha256(f"{code}:{dataset_ids}:{data_key}".encode()).hexdigest()[:10]
    cid = f"comp:{tool_name}:{digest}"

    report: dict[str, Any] = {
        "status": "ok" if job_res.status in ("completed", "repaired") else job_res.status,
        "exit_code": job_res.exit_code,
        "stdout": job_res.stdout,
        "stderr": job_res.stderr,
        "result": job_res.result,
        "figures": job_res.figures,
        "tables": job_res.tables,
        "downloads": job_res.downloads,
        "reproducibility_bundle": job_res.reproducibility_bundle,
        "validation": job_res.validation_report,
        "runtime_manifest": {
            "versions": job_res.runtime_versions,
            "runtime_digest": job_res.runtime_digest,
            "isolation": job_res.isolation,
        },
        "policy": job_res.policy,
        "canonical_id": cid,
        "job_id": job_res.job_id,
        "seconds": job_res.elapsed_seconds,
        "inputs": [{"dataset_id": i.dataset_id, "name": i.name, "kind": i.kind} for i in inputs],
        "error": job_res.error or (job_res.stderr if job_res.exit_code != 0 else None),
        "timings": job_res.timings,
    }
    if job_res.notes:
        report["notes"] = job_res.notes
    if job_res.repaired_code:
        report["repaired_code"] = job_res.repaired_code
        report["repair_reason"] = job_res.repair_reason

    if job_res.status in ("completed", "repaired"):
        cids = {"computation_id": cid}
        if inputs:
            cids["dataset_id"] = ",".join(i.dataset_id for i in inputs)
        return ToolResult(
            success=True,
            tool_name=tool_name,
            data=report,
            canonical_ids=cids,
            metadata={"sandbox": job_res.isolation},
        )

    error_type = {
        "timeout": ErrorType.TIMEOUT,
        "policy_violation": ErrorType.VALIDATION_ERROR,
        "failed_validation": ErrorType.VALIDATION_ERROR,
        "unavailable": ErrorType.SIMULATION_FAILED,
        "overloaded": ErrorType.UPSTREAM_API_ERROR,
    }.get(str(job_res.status), ErrorType.INTERNAL_ERROR)

    detail = job_res.error or report.get("error") or job_res.status
    return ToolResult(success=False, tool_name=tool_name, data=report, error=str(detail)[:600], error_type=error_type)


def _run_python_impl(
    tool_name: str, code: str, dataset_ids: list[str] | None = None, timeout_s: int = 60, data: dict[str, Any] | None = None
) -> Any:
    from tribos.scientific.worker import get_python_worker

    job, inputs, refused = _prepare_run(tool_name, code, dataset_ids, timeout_s, data)
    if refused is not None:
        return refused
    return _tool_result(tool_name, code, dataset_ids, data, inputs, get_python_worker().execute_job_sync(job))


async def _run_python_async(
    tool_name: str, code: str, dataset_ids: list[str] | None, timeout_s: int, data: dict[str, Any] | None
) -> Any:
    """The same for the tool registry: when the call is cancelled or its time is over, the program stops as well."""
    from tribos.scientific.worker import get_python_worker

    job, inputs, refused = await asyncio.to_thread(_prepare_run, tool_name, code, dataset_ids, timeout_s, data)
    if refused is not None:
        return refused
    worker = await asyncio.to_thread(get_python_worker)  # the first call looks for a container engine
    return _tool_result(tool_name, code, dataset_ids, data, inputs, await worker.execute_job(job))


def run_analysis(code: str, dataset_ids: list[str] | None = None, timeout_s: int = 60,
                 inputs: dict[str, Any] | None = None) -> Any:
    """Executor for analysis_run_python (and backward-compatible callers)."""
    return _run_python_impl(TOOL_NAME, code, dataset_ids or [], timeout_s, inputs)


def run_calcula_python(code: str, dataset_ids: list[str] | None = None, timeout_s: int = 60,
                       inputs: dict[str, Any] | None = None) -> Any:
    """Executor for calcula_run_python."""
    return _run_python_impl(CALCULA_RUN_TOOL, code, dataset_ids or [], timeout_s, inputs)


async def _registered_analysis(code: str, dataset_ids: list[str] | None = None, timeout_s: int = 60,
                               inputs: dict[str, Any] | None = None) -> Any:
    return await _run_python_async(TOOL_NAME, code, dataset_ids or [], timeout_s, inputs)


async def _registered_calcula(code: str, dataset_ids: list[str] | None = None, timeout_s: int = 60,
                              inputs: dict[str, Any] | None = None) -> Any:
    return await _run_python_async(CALCULA_RUN_TOOL, code, dataset_ids or [], timeout_s, inputs)


MAX_WHOLE_FILE_BYTES = 200 * 2**20


def _significant(value: Any, digits: int = 7) -> Any:
    """Rounded to significant digits: with a fixed number of decimals a nanofarad became 0.0."""
    return float(f"{float(value):.{digits}g}")


def _semicolon_options(path: str) -> dict[str, str]:
    """How to read a .csv written where the comma is the decimal sign: columns split by semicolons."""
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        lines = [line for line in (fh.readline(20_000) for _ in range(20)) if line.strip()]
    if not lines or ";" not in lines[0] or any(line.count(";") != lines[0].count(";") for line in lines):
        return {}
    return {"sep": ";", "decimal": ","} if any(re.search(r"\d,\d", line) for line in lines[1:]) else {"sep": ";"}


def _describe_resolved_file(inp: Any) -> dict[str, Any]:
    ext = os.path.splitext(inp.path)[1].lower()
    if inp.kind == "table" or ext in (".csv", ".tsv", ".xlsx", ".parquet", ".json"):
        import pandas as pd

        from tribos.datasets.validators import MAX_TABLE_ROWS

        most = MAX_TABLE_ROWS + 1
        notes: list[str] = []
        if ext in (".parquet", ".json") and os.path.getsize(inp.path) > MAX_WHOLE_FILE_BYTES:
            # These two are read whole, whatever the number of rows asked for.
            raise ValueError(f"The file is larger than {MAX_WHOLE_FILE_BYTES // 2**20} MB; read it in parts in the sandbox.")
        if ext == ".tsv" or inp.sep == "\t":
            df = pd.read_csv(inp.path, sep="\t", nrows=most)
        elif ext == ".xlsx":
            with pd.ExcelFile(inp.path) as book:
                sheets = [str(s) for s in book.sheet_names]
                df = book.parse(nrows=most)
            if len(sheets) > 1:
                more = f" and {len(sheets) - 21} more" if len(sheets) > 21 else ""
                notes.append(f"This describes only the first sheet, {sheets[0]!r}. The file also has: "
                             f"{', '.join(repr(s) for s in sheets[1:21])}{more}; read them with sheet_name=....")
        elif ext == ".parquet":
            df = pd.read_parquet(inp.path)
        elif ext == ".json":
            df = pd.read_json(inp.path)
        else:
            df = pd.read_csv(inp.path, nrows=most)
            if len(df.columns) == 1 and ";" in str(df.columns[0]) and (options := _semicolon_options(inp.path)):
                df = pd.read_csv(inp.path, nrows=most, **options)
                notes.append("The columns are separated by semicolons; read the file with pd.read_csv(name, "
                             + ", ".join(f"{k}={v!r}" for k, v in options.items()) + ").")
        partial = len(df) > MAX_TABLE_ROWS
        df = df.head(MAX_TABLE_ROWS)
        cols = [{"name": str(c), "dtype": str(t), "missing": int(df[c].isna().sum())} for c, t in list(df.dtypes.items())[:100]]
        numeric = df.select_dtypes(include="number")
        summary_stats: dict[str, Any] = {}
        if not numeric.empty:
            desc = numeric.describe()
            summary_stats = {str(col): {str(stat): _significant(val) for stat, val in desc[col].items() if pd.notna(val)} for col in list(numeric.columns)[:50]}
        if partial:
            notes.insert(0, f"Only the first {MAX_TABLE_ROWS:,} rows were read; the counts and statistics are theirs.")
        if df.shape[1] > 100 or numeric.shape[1] > 50:
            notes.append(f"Listed: {min(df.shape[1], 100)} of {df.shape[1]} columns, statistics for "
                         f"{min(numeric.shape[1], 50)} of {numeric.shape[1]} numeric columns.")
        head = df.head(5)
        return {
            "dataset_id": inp.dataset_id,
            "name": inp.name,
            "kind": "table",
            "n_rows": int(df.shape[0]),
            "n_columns": int(df.shape[1]),
            "columns": cols,
            "summary_statistics": summary_stats,
            **({"note": " ".join(notes)} if notes else {}),
            # An empty cell is NaN, which is not JSON.
            "head": head.astype(object).where(head.notna(), None).to_dict(orient="records"),
        }

    if inp.kind in ("hdf5", "h5ad") or ext in (".h5", ".hdf5", ".h5ad"):
        import h5py

        datasets_info: list[dict[str, Any]] = []
        n_datasets = 0
        from tribos.datasets.validators import check_hdf5_structure

        with h5py.File(inp.path, "r") as f:
            check_hdf5_structure(f)  # no links out of the file, no virtual or external data

            def _visit(name: str, obj: Any) -> None:
                nonlocal n_datasets
                if not isinstance(obj, h5py.Dataset):
                    return
                n_datasets += 1
                if len(datasets_info) < 100:
                    datasets_info.append({
                        "path": name,
                        "shape": [int(s) for s in obj.shape],
                        "dtype": str(obj.dtype),
                    })

            f.visititems(_visit)
            attrs = {str(k): str(v)[:200] for k, v in list(f.attrs.items())[:30]}
        return {
            "dataset_id": inp.dataset_id,
            "name": inp.name,
            "kind": "hdf5",
            "datasets": datasets_info,
            "attributes": attrs,
            **({"note": f"Listed: 100 of {n_datasets} datasets."} if n_datasets > 100 else {}),
        }

    if inp.kind == "mat" or ext == ".mat":
        from scipy import io as spio

        info = spio.whosmat(inp.path)
        variables = [{"name": str(name), "shape": [int(s) for s in shape], "dtype": str(dtype)} for name, shape, dtype in info[:100]]
        return {
            "dataset_id": inp.dataset_id,
            "name": inp.name,
            "kind": "mat",
            "variables": variables,
            **({"note": f"Listed: 100 of {len(info)} variables."} if len(info) > 100 else {}),
        }

    raise ValueError(f"Unsupported dataset kind {inp.kind!r}")


def describe_dataset(dataset_id: str) -> Any:
    """Executor for calcula_describe_dataset."""
    from tribos.agentic.sandbox import current_scope, resolve_inputs, sandbox_enabled
    from tribos.tools.registry import ErrorType, ToolResult

    if not sandbox_enabled():
        return ToolResult(
            success=False,
            tool_name=CALCULA_DESCRIBE_TOOL,
            data={"status": "disabled"},
            error="Sandbox dataset inspection is disabled (set TRIBOS_SANDBOX=on to enable it).",
            error_type=ErrorType.VALIDATION_ERROR,
        )
    inputs, errors = resolve_inputs(current_scope(), [dataset_id])
    if errors or not inputs:
        return ToolResult(
            success=False,
            tool_name=CALCULA_DESCRIBE_TOOL,
            data={"status": "error", "errors": errors},
            error="; ".join(errors)[:400] if errors else f"Dataset {dataset_id} not available",
            error_type=ErrorType.DATASET_REQUIRED,
        )
    try:
        summary = _describe_resolved_file(inputs[0])
        cid = f"comp:{CALCULA_DESCRIBE_TOOL}:{inputs[0].dataset_id}"
        summary["canonical_id"] = cid
        return ToolResult(
            success=True,
            tool_name=CALCULA_DESCRIBE_TOOL,
            data=summary,
            canonical_ids={"dataset_id": inputs[0].dataset_id, "computation_id": cid},
        )
    except Exception as exc:  # noqa: BLE001
        return ToolResult(
            success=False,
            tool_name=CALCULA_DESCRIBE_TOOL,
            error=f"{type(exc).__name__}: {exc}",
            error_type=ErrorType.INTERNAL_ERROR,
        )


def register_tools(registry: Any) -> None:
    """Register Calcula tools (`calcula_run_python`, `calcula_describe_dataset`, and alias `analysis_run_python`)."""
    from tribos.agentic.sandbox import sandbox_enabled
    from tribos.tools.registry import AdapterType, ToolUniverseEntry

    if not sandbox_enabled():
        return

    run_desc = (
        "Run Python computation and data analysis code (numpy, scipy, sympy, mpmath, networkx, pint, pandas, "
        "statsmodels, scikit-learn, matplotlib, h5py) in an isolated subprocess sandbox with no network. "
        "Set `result` to the computed values; open matplotlib figures are returned as PNG."
    )
    run_tags = ["analysis", "computation", "statistics", "code", "sandbox", "sympy", "numpy", "scipy", "pandas", "codeact", "plot"]

    registry.register(
        ToolUniverseEntry(
            name=CALCULA_RUN_TOOL,
            description=run_desc,
            domain="analysis",
            adapter_type=AdapterType.LOCAL_COMPUTE,
            input_schema=AnalysisRunInput,
            canonical_id_types=["dataset_id", "computation_id"],
            timeout_seconds=120.0,
            tags=run_tags,
        ),
        executor=_registered_calcula,
    )
    registry.register(
        ToolUniverseEntry(
            name=TOOL_NAME,
            description=run_desc,
            domain="analysis",
            adapter_type=AdapterType.LOCAL_COMPUTE,
            input_schema=AnalysisRunInput,
            canonical_id_types=["dataset_id", "computation_id"],
            timeout_seconds=120.0,
            tags=run_tags,
        ),
        executor=_registered_analysis,
    )
    registry.register(
        ToolUniverseEntry(
            name=CALCULA_DESCRIBE_TOOL,
            description=(
                "Inspect an attached dataset (table CSV/TSV/XLSX/Parquet/JSON, HDF5 .h5/.hdf5, or MATLAB .mat) and "
                "return its schema, dimensions, column/variable types, and summary statistics."
            ),
            domain="analysis",
            adapter_type=AdapterType.LOCAL_COMPUTE,
            input_schema=CalculaDescribeDatasetInput,
            canonical_id_types=["dataset_id", "computation_id"],
            timeout_seconds=30.0,
            # `user_data`: it reads a file one user uploaded, so a recorded call is never replayed (provenance/rerun.py).
            tags=["analysis", "dataset", "schema", "describe", "table", "hdf5", "mat", "user_data"],
        ),
        executor=describe_dataset,
    )


__all__ = [
    "AnalysisRunInput",
    "CALCULA_DESCRIBE_TOOL",
    "CALCULA_RUN_TOOL",
    "CalculaDescribeDatasetInput",
    "TOOL_NAME",
    "describe_dataset",
    "register_tools",
    "run_analysis",
    "run_calcula_python",
]
