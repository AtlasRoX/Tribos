"""
Real operations in the staged runtime, run by build.ps1: `runtime/python.exe -I check_runtime.py <backend folder>`.

Pruning removes files that look unused. This shows that what is left still computes, draws, reads and writes.
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.util
import io
import os
import re
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from importlib import metadata
from pathlib import Path

CHECKS: list[Callable[[], object]] = []


def check(fn: Callable[[], object]) -> Callable[[], object]:
    CHECKS.append(fn)
    return fn


def close(a: float, b: float, rel: float = 1e-6) -> None:
    assert abs(a - b) <= rel * abs(b), f"{a} is not {b}"


@check
def visual_cpp_runtime_is_bundled() -> str:
    """A PC without the Visual C++ package has none of these libraries, and the build machine would hide that."""
    root = Path(sys.executable).parent
    binaries = [p for p in root.rglob("*") if p.suffix.lower() in (".pyd", ".dll", ".exe")]
    # Found beside python.exe by everyone, and by a package in its own folders (name/ and name.libs/).
    owner = {p: p.relative_to(root).parts[:-1][2:3] or ("",) for p in binaries}
    shipped = {(owner[p][0].removesuffix(".libs").lower(), p.name.lower()) for p in binaries}
    missing = set()
    for path in binaries:
        data = path.read_bytes().lower()
        for match in re.finditer(rb"140[-\w]*\.dll", data):
            library = re.search(rb"(msvcp|vcruntime|vcomp|concrt|vcamp|mfc)$", data[max(0, match.start() - 12) : match.start()])
            if not library:
                continue
            name = (library[0] + match[0]).decode()
            if not {("", name), (owner[path][0].removesuffix(".libs").lower(), name)} & shipped:
                missing.add(f"{path.relative_to(root)} needs {name}")
    assert not missing, sorted(missing)

    import _cvxcore  # noqa: F401
    import onnxruntime  # noqa: F401

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetModuleHandleW.restype = ctypes.c_void_p
    kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
    for name in ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        loaded = ctypes.create_unicode_buffer(1024)
        kernel.GetModuleFileNameW(kernel.GetModuleHandleW(name), loaded, 1024)
        assert Path(loaded.value).parent == root, f"{name} was loaded from {loaded.value!r}"
    return f"{len(binaries)} binaries"


@check
def every_dependency_imports() -> str:
    names = """CoolProp PIL bs4 clarabel cv2 cvxpy docx dotenv fastapi flint fontTools fpdf greenlet grpc h2 h5py httpx
    huggingface_hub indra_ocr jinja2 joblib jwt langchain langchain_core langchain_openai langgraph langsmith lxml.etree
    markdown_it matplotlib.pyplot mem0 mpl_toolkits.mplot3d mpmath multipart networkx numpy onnxruntime openai openpyxl orjson
    osqp pandas pint playwright.sync_api posthog psutil pyarrow.parquet pydantic pypdf pypdfium2 python_multipart qdrant_client rdkit.Chem
    regex requests scipy skfem sklearn soupsieve sqlalchemy sympy tabulate tiktoken tqdm uvicorn websockets win32file
    xlsxwriter yaml zstandard""".split()
    for name in names:
        importlib.import_module(name)
    return f"{len(names)} packages"


@check
def numerics() -> None:
    import numpy as np
    from scipy import fft, integrate, interpolate, linalg, optimize, signal, sparse, spatial, special, stats
    from scipy.sparse.linalg import spsolve

    h = linalg.hilbert(6)
    close(linalg.det(h), 5.3673e-18, 1e-3)
    assert np.allclose(np.linalg.inv(h) @ h, np.eye(6), atol=1e-6)
    close(integrate.quad(lambda x: np.exp(-x * x), -np.inf, np.inf)[0], np.sqrt(np.pi))
    ode = integrate.solve_ivp(lambda t, y: [y[1], -y[0]], (0, np.pi), [0, 1], method="DOP853", rtol=1e-10, atol=1e-12)
    close(ode.y[1, -1], -1)
    close(optimize.brentq(np.cos, 1, 2), np.pi / 2)
    close(optimize.minimize(optimize.rosen, [1.3, 0.7], method="BFGS").x[0], 1, 1e-4)
    close(optimize.linprog([-1, -2], [[1, 1]], [4], method="highs").fun, -8)
    close(special.jv(0, 2.404825557695773) + 1, 1)
    close(stats.norm.ppf(0.975), 1.959963984540054)
    assert stats.ttest_ind([1, 2, 3, 4], [2, 3, 4, 9]).pvalue > 0.05
    assert np.allclose(fft.ifft(fft.fft(np.arange(8.0))), np.arange(8.0))
    assert signal.butter(4, 0.2)[0].size == 5 and spatial.ConvexHull(np.random.rand(20, 2)).volume > 0
    close(float(interpolate.CubicSpline([0, 1, 2, 3], [0, 1, 8, 27])(1.5)), 3.375)
    a = sparse.diags([-1, 2, -1], [-1, 0, 1], (50, 50), format="csc")
    assert np.allclose(a @ spsolve(a, np.ones(50)), 1)


@check
def symbolics() -> None:
    import flint
    import mpmath
    import sympy as sp

    x = sp.symbols("x")
    assert sp.integrate(sp.exp(-(x**2)), (x, -sp.oo, sp.oo)) == sp.sqrt(sp.pi)
    f = sp.Function("f")
    assert sp.dsolve(f(x).diff(x, 2) + f(x), f(x)).has(sp.cos(x))
    assert sp.factor(x**4 - 1) == (x - 1) * (x + 1) * (x**2 + 1) and sp.latex(sp.Rational(1, 2)) == r"\frac{1}{2}"
    assert sp.lambdify(x, sp.sin(x) ** 2, "numpy")(0.0) == 0 and sp.solve(x**2 - 2, x)[1] == sp.sqrt(2)
    assert str(flint.fmpz_poly([-1, 0, 1]).factor()[1]) and mpmath.zeta(2) - mpmath.pi**2 / 6 < 1e-12


@check
def optimisation_and_finite_elements() -> None:
    import cvxpy as cp
    import numpy as np
    import skfem
    import sympy as sp
    from skfem.helpers import dot, grad
    from tribos.writer.poly_facts import sos_certificate

    z = cp.Variable((2, 2), symmetric=True)
    close(cp.Problem(cp.Minimize(cp.trace(z)), [z >> 0, z[0, 1] == 1]).solve(solver="CLARABEL"), 2, 1e-5)
    x, y = sp.symbols("x y")
    assert sos_certificate(sp.expand((x - y) ** 2 + (x + 2 * y) ** 2), [x, y], [(1, 0), (0, 1)])
    basis = skfem.Basis(skfem.MeshTri().refined(5), skfem.ElementTriP1())
    k = skfem.BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(basis)
    b = skfem.LinearForm(lambda v, w: 1.0 * v).assemble(basis)
    close(float(np.max(skfem.solve(*skfem.condense(k, b, D=basis.get_dofs())))), 0.07367, 5e-3)


@check
def engineering_and_chemistry() -> None:
    import pint
    from CoolProp.CoolProp import PropsSI
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, Draw, rdMolDescriptors

    close(pint.UnitRegistry().Quantity(1, "atm").to("kPa").magnitude, 101.325)
    close(PropsSI("T", "P", 101325, "Q", 0, "Water"), 373.124, 1e-4)
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    close(Descriptors.MolWt(mol), 180.159, 1e-4)
    assert rdMolDescriptors.CalcMolFormula(mol) == "C9H8O4"
    assert Chem.FindMolChiralCenters(Chem.MolFromSmiles("C[C@H](N)C(=O)O")) == [(1, "S")]
    assert AllChem.EmbedMolecule(Chem.AddHs(mol), randomSeed=1) == 0 and Draw.MolToImage(mol).size == (300, 300)


@check
def data_files() -> None:
    import h5py
    import pandas as pd
    from scipy import io as sio
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LinearRegression

    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [1.0, 3.0, 5.0, 7.0]})
    with tempfile.TemporaryDirectory() as tmp:
        for suffix, write, read in (("parquet", frame.to_parquet, pd.read_parquet), ("feather", frame.to_feather, pd.read_feather),
                                    ("xlsx", frame.to_excel, pd.read_excel), ("csv", frame.to_csv, pd.read_csv)):
            path = f"{tmp}/t.{suffix}"
            write(path, **({} if suffix in ("parquet", "feather") else {"index": False}))
            assert read(path).equals(frame) or suffix == "xlsx" and (read(path) == frame).all().all(), suffix
        with h5py.File(f"{tmp}/t.h5", "w") as f:
            f.create_dataset("d", data=frame["x"], compression="gzip")
            assert f["d"][3] == 3
        sio.savemat(f"{tmp}/t.mat", {"a": frame.to_numpy()})
        assert sio.loadmat(f"{tmp}/t.mat")["a"].shape == (4, 2)
    close(LinearRegression().fit(frame[["x"]], frame["y"]).coef_[0], 2)
    assert len(set(KMeans(2, n_init=1, random_state=0).fit_predict(frame))) == 2


@check
def figures_and_documents() -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from docx import Document
    from playwright.sync_api import sync_playwright
    from pypdf import PdfReader
    from tribos.export import thesis

    figure, axes = plt.subplots(1, 2, subplot_kw={"projection": "3d"})
    axes[0].plot([0, 1], [0, 1], [0, 1])
    axes[1].set_title(r"$\int_0^1 x^2\,dx$")
    for kind in ("png", "svg", "pdf"):
        out = io.BytesIO()
        figure.savefig(out, format=kind)
        assert out.tell() > 2000, kind
    doc = {"title": "T", "goal": "g", "campaign_id": "c", "thesis": {"title": "T", "chapters": [
        {"title": "One", "markdown": "Text $x^2$ and **bold**.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"}]}}
    assert "Text" in "".join(p.text for p in Document(io.BytesIO(thesis.thesis_docx(doc, ""))).paragraphs)
    os.environ["TRIBOS_THESIS_PDF_ENGINE"] = "fpdf"
    pdf, _ = thesis.thesis_pdf(doc, "")
    assert "Text" in PdfReader(io.BytesIO(pdf)).pages[1].extract_text()
    assert "katex" in thesis.thesis_html(doc, "").lower()
    with sync_playwright() as p:  # starts the bundled driver (node.exe)
        return p.chromium.name + " driver"


@check
def attached_images_and_pdfs() -> str:
    """What reads an attached photo or PDF, up to the OCR models, which are downloaded on first use."""
    import cv2
    import indra_ocr  # noqa: F401
    import numpy as np
    import onnxruntime
    import pypdfium2
    from fpdf import FPDF
    from tribos.vision import ocr

    image = np.full((60, 200, 3), 255, np.uint8)
    cv2.putText(image, "E = mc2", (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    ok, png = cv2.imencode(".png", image)
    assert ok and np.array_equal(cv2.imdecode(png, cv2.IMREAD_COLOR), image)  # PNG is lossless
    pdf = FPDF(unit="pt", format=(300, 200))
    pdf.add_page()
    pdf.set_font("Helvetica", size=40)
    pdf.cell(text="Hello")
    page = pypdfium2.PdfDocument(bytes(pdf.output()))[0].render(scale=2).to_numpy()
    assert page.shape[:2] == (400, 600) and page.min() < 50 < 200 < page.max(), page.shape
    assert ocr.available() and "CPUExecutionProvider" in onnxruntime.get_available_providers()
    return f"cv2 {cv2.__version__}, onnxruntime {onnxruntime.__version__}; OCR models not loaded"


@check
def sandboxed_code() -> None:
    from tribos.agentic.sandbox.runner import run_code

    out = run_code("import numpy as np, sympy as sp, sklearn, matplotlib.pyplot as plt\nplt.plot([1, 2])\n"
                   "result = float(np.trapezoid([0, 1], [0, 1])) if hasattr(np, 'trapezoid') else float(np.trapz([0, 1], [0, 1]))")
    assert out["status"] == "ok" and out["result"] == 0.5 and len(out["figures"]) == 1, out


@check
def optional_models_are_absent_and_fall_back() -> str:
    from tribos.agentic import nli, tool_retrieval

    for name in ("torch", "transformers", "sentence_transformers"):
        assert importlib.util.find_spec(name) is None, name
    assert nli.get_cross_encoder(require_cached=False) is None
    os.environ["TRIBOS_TOOL_EMBEDDINGS"] = "some/model"
    assert tool_retrieval._dense_ranking("q", ["a"]) is None
    return "NLI and tool embeddings"


@check
def the_tools_register_and_the_version_is_known() -> str:
    from tribos.extensions import EXTENSION_MODULES, load_extensions
    from tribos.tools.registry import get_tool_registry

    tools = get_tool_registry().list_tools()
    missing = set(EXTENSION_MODULES) - {module.__name__ for module in load_extensions()}
    assert not missing, missing
    assert len(tools) > 20
    return f"{len(tools)} tools, tribos {metadata.version('tribos')}"


def main() -> int:
    sys.path.insert(0, sys.argv[1])
    sys.dont_write_bytecode = True
    failed = 0
    with tempfile.TemporaryDirectory(prefix="tribos-check-", ignore_cleanup_errors=True) as data:
        os.environ["TRIBOS_DATA_DIR"] = data
        for fn in CHECKS:
            started = time.perf_counter()
            try:
                note = fn() or ""
            except Exception:  # noqa: BLE001 - report every broken part, not only the first
                failed += 1
                note = "FAILED\n" + traceback.format_exc()
            print(f"   {time.perf_counter() - started:5.1f} s  {fn.__name__.replace('_', ' ')}  {note}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
