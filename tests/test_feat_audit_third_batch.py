"""What was left open after the second audit: format templates, decimal commas, conclusions without a unit, pinned switches."""

from __future__ import annotations

import pytest

from tribos.agentic.sandbox.policy import check_code
from tribos.agents.orchestration.second_solve import _given_back
from tribos.verify.digit_groups import decimal_commas_as_points
from tribos.verify.math_claims import audit_answer


@pytest.mark.parametrize("code", [
    '("{0._" + "_class__}").format(1)',
    't = "{0._"\nt += "_class__}"\nt.format(1)',
    'a = "_"\nf"{{0.{a}_class_{a}}}".format(1)',
    '"".join(["{0._", "_class__}"]).format(1)',
    'str.format("{0._" + "_class__}", 1)',
    '"}__ssalc__.0{"[::-1].format(1)',
    '(chr(123) + "0.x}").format(1)',
    '"{{0.{}}}".format("_" + "_class__").format(1)',
    'f = ("{0._" + "_class__}").format\nf(1)',
    'import string\nstring.Formatter().format("{0._" + "_class__}", 1)',
    'getattr("{0._" + "_class__}", "format")(1)',
    '"".join(chr(i) for i in [123]).format(1)',
    '("{0.X_class__}".replace("X", "_")).format(1)',
])
def test_a_format_template_that_is_put_together_is_refused(code):
    assert check_code(code)


@pytest.mark.parametrize("code", [
    'print(("{:<10}" * 4).format(1, 2, 3, 4))',
    'print("  ".join(["{:>8}"] * 3).format(1, 2, 3))',
    'print("  ".join(["{:>8}", "{:.3f}"]).format(1, 2))',
    'w = 5\nprint(f"{{:<{w}}}".format("a"))',
    'ws = [3, 4]\nprint(" | ".join(f"{{:<{w}}}" for w in ws).format(1, 2))',
    'h = "{:>8}"\nh += "{:>9}"\nprint(h.format(1, 2))',
    'import pandas as pd\nd = pd.DataFrame()\nd.style.format({"a": "{:.2f}"})',
    'def show(t, x):\n    return t.format(x)',
    'print(*map("{:.2f}".format, [1]))',
    'print("{:{}}".format(1, 5))',
])
def test_ordinary_tables_are_formatted(code):
    assert check_code(code) == []


def test_decimal_commas_beside_a_decimal_point():
    text = "This uses version 2.1.\n\n$1,5 + 2,5 = 4,0$"
    assert decimal_commas_as_points(text) == "This uses version 2.1.\n\n$1.5 + 2.5 = 4.0$"
    for same in ("Version 2.1.\n\n$\\max(1,5 + 2,5)$", "Version 2.1.\n\n$(1,5) + (2,5) = (3,10)$", "$1,5 + 2,5 = 4,0$ and 2.1"):
        assert decimal_commas_as_points(same) == same


def _conclusions(text: str, question: str = "") -> list[str]:
    return [c.status for c in audit_answer(text, question).claims if c.kind == "conclusion"]


def test_a_concluded_number_without_a_unit_is_compared_with_the_working():
    working = r"$\eta = 1 - 300/500 = 0.4$." + "\n\n"
    assert _conclusions(working + "Therefore, the efficiency is 0.6.") == ["failed"]
    assert _conclusions(working + r"Therefore, the efficiency is 4\%.") == ["failed"]
    assert _conclusions(r"$Re = 1000 \cdot 2 \cdot 0.05/0.001 = 100000$." + "\n\nThus the Reynolds number is 10000.") == ["failed"]


@pytest.mark.parametrize(("text", "question"), [
    (r"$\eta = 0.4$." + "\n\n" + r"Therefore, the efficiency is 40\%.", ""),
    (r"$\eta = 0.4238$." + "\n\nTherefore, the efficiency is 0.42.", ""),
    (r"$\eta = 0.4$." + "\n\nTherefore, the efficiency is 0.6.", "The real efficiency is 0.6 of the ideal one."),
    (r"$\eta_1 = 0.4$, $\eta_2 = 0.5$." + "\n\nTherefore, the efficiency is 0.2.", ""),  # their product: two values, no verdict
    (r"$x = 0.4$." + "\n\nTherefore, the efficiency is 0.6.", ""),  # x is not known to be the efficiency
    (r"$\eta = 0.4$." + "\n\nTherefore, the efficiency is not 0.6.", ""),
])
def test_a_concluded_number_with_another_explanation_is_no_error(text, question):
    assert "failed" not in _conclusions(text, question)


def test_a_given_quantity_returned_in_another_unit_is_noticed():
    question = "A plate of 40 mm thickness is heated from 20 °C. Find the time."
    assert _given_back(question, r"\boxed{0.04 m}") == "40 mm"
    assert _given_back(question, r"\boxed{40 mm}") == "40 mm"
    assert _given_back(question, r"\boxed{0.05 m}") == ""
    assert _given_back(question, r"\boxed{40 s}") == ""


def test_what_every_ablation_shares_is_written_out():
    from tribos.eval.ablation.config import LayerToggleConfig

    shared = {"TRIBOS_SECOND_SOLVE": "1", "TRIBOS_FORMAL": "1", "TRIBOS_MC_VOTES": "1"}
    for name in ("core", "full", "core+gaps"):
        assert shared.items() <= LayerToggleConfig.parse(name).environment().items()


def test_ratings_are_limited(monkeypatch, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.backend.auth import get_current_user
    from app.backend.limits import UserRateLimiter
    from app.backend.routers import feedback

    monkeypatch.setenv("TRIBOS_FEEDBACK_DIR", str(tmp_path))
    monkeypatch.setattr(feedback, "_rate", UserRateLimiter(2, 60.0))
    app = FastAPI()
    app.include_router(feedback.router)
    app.dependency_overrides[get_current_user] = lambda: "someone"
    client = TestClient(app)
    codes = [client.post("/api/feedback", json={"rating": "up", "run_id": str(i)}).status_code for i in range(3)]
    assert codes == [200, 200, 429] and len(feedback.latest_ratings()) == 2


def test_a_worker_that_crashes_says_why(monkeypatch):
    from tribos.writer import fact_worker

    monkeypatch.setattr(fact_worker, "_BOOT", "import sys; sys.stdin.readline(); raise RuntimeError('no such library')")
    worker = fact_worker._Worker()
    try:
        with pytest.raises(fact_worker.FactWorkerError, match="no such library"):
            worker.ask("ode", "x' = 1", 20.0)
    finally:
        worker.kill()


def test_the_vendored_gate_reads_uploads_and_universities_as_web_pages():
    from tribos.agents import lumo
    from tribos.agents.context_gate import url_class

    assert lumo.__version__ == "1.4.0"
    for url in ("https://zenodo.org/records/1", "https://people.example.edu/~x", "https://www.example.ac.uk/notes"):
        assert url_class(url) == "external"
