"""Thesis PDF without Playwright's Chromium: the installed Edge or Chrome prints it instead (the desktop app)."""

from __future__ import annotations

from typing import Any

import pytest

from tribos.export import thesis as tx

playwright = pytest.importorskip("playwright.sync_api")


class FakeChromium:
    """Records each launch; `installed` are the channels that start (None is Playwright's own Chromium)."""

    def __init__(self, *installed: str | None) -> None:
        self.installed, self.launches = installed, []

    def launch(self, channel: str | None = None) -> Any:
        self.launches.append(channel)
        if channel not in self.installed:
            raise playwright.Error(f"BrowserType.launch: Executable doesn't exist ({channel})\nRun playwright install")
        return f"browser:{channel}"


def test_playwrights_chromium_is_used_when_it_is_installed():
    chromium = FakeChromium(None, "msedge")
    assert tx._launch_browser(chromium) == "browser:None" and chromium.launches == [None]


def test_edge_is_used_when_there_is_no_chromium():
    chromium = FakeChromium("msedge")
    assert tx._launch_browser(chromium) == "browser:msedge" and chromium.launches == [None, "msedge"]


def test_chrome_is_used_when_edge_was_removed():
    chromium = FakeChromium("chrome")
    assert tx._launch_browser(chromium) == "browser:chrome" and chromium.launches == [None, "msedge", "chrome"]


def test_without_any_browser_the_error_reaches_the_fpdf_fallback(monkeypatch):
    chromium = FakeChromium()
    with pytest.raises(playwright.Error):
        tx._launch_browser(chromium)

    def no_browser(*_: Any) -> bytes:
        return tx._launch_browser(FakeChromium())

    monkeypatch.setattr(tx, "_chromium_pdf", no_browser)
    monkeypatch.setenv("TRIBOS_THESIS_PDF_ENGINE", "auto")
    pdf, engine = tx.thesis_pdf({"title": "T", "goal": "g", "thesis": {"title": "T", "chapters": []}}, "")
    assert pdf.startswith(b"%PDF") and engine == "fpdf"
