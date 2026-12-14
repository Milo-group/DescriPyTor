"""The visual extractor's 3D view: resizable and remembered, the folded toolbar still reaches every control, a bad paste
leaves the molecule alone. Needs playwright and Chrome (skipped without)."""
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CTRL = ["loadFileBtn", "loadExampleMolBtn", "pasteBtn", "fbNames", "fbValues", "fbLabelSize", "labelToggle", "viewH", "viewPicks",
        "viewClean", "measureBtn", "recenterBtn", "screenshotBtn", "fbOpen", "fbHelp", "valsList", "seriesBox", "stericBox"]


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    sync_api = pytest.importorskip("playwright.sync_api")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    code = "import sys; sys.path.insert(0, sys.argv.pop(1)); from descripytor.cli import main; sys.exit(main())"
    server = subprocess.Popen([sys.executable, "-c", code, str(ROOT), "visual", "--no-browser", "--port", str(port)],
                              cwd=str(tmp_path_factory.mktemp("cwd")), env=dict(os.environ, PYTHONPATH=str(ROOT)),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=2); break
            except Exception: time.sleep(0.5)
        with sync_api.sync_playwright() as pw:
            try: browser = pw.chromium.launch(channel="chrome")
            except Exception as e: pytest.skip(f"no Chrome for playwright: {e}")
            pg = browser.new_page(viewport=dict(width=1280, height=800))
            pg.errors = []
            pg.on("pageerror", lambda e: pg.errors.append(str(e)))
            pg.on("console", lambda m: pg.errors.append(m.text) if m.type == "error" else None)
            pg.goto(f"http://127.0.0.1:{port}/visual", wait_until="networkidle")
            pg.evaluate("localStorage.setItem('descripytorTourSeen', '1'); localStorage.removeItem('descripytorViewSize')")
            pg.reload(wait_until="networkidle")
            pg.wait_for_function("typeof figReady !== 'undefined' && figReady && nAtoms > 0", timeout=90000)
            yield pg
            browser.close()
    finally:
        server.kill()


def _drag(pg, sel, dx, dy):
    b = pg.locator(sel).bounding_box()
    x, y = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
    pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x + dx, y + dy, steps=5); pg.mouse.up()


def _size(pg):
    return pg.evaluate("""(() => { const c = document.getElementById('viewer-card').getBoundingClientRect();
        const s = document.getElementById('pickerFrame').contentDocument.querySelector('svg').getBoundingClientRect();
        return [Math.round(c.width), Math.round(c.height), Math.round(s.width), Math.round(s.height)]; })()""")


def test_the_view_is_resizable_refits_and_is_remembered(page):
    w0, h0, sw0, sh0 = _size(page)
    _drag(page, "#cGrip", 100, 0)
    _drag(page, "#vGrip", 0, -150)
    w1, h1, sw1, sh1 = _size(page)
    assert w1 == w0 + 100 and h1 == h0 - 150
    assert sw1 > sw0 and sh1 < sh0 and abs(sw1 - w1) <= 4          # the figure follows the card
    page.reload(wait_until="networkidle")
    page.wait_for_function("typeof figReady !== 'undefined' && figReady && nAtoms > 0", timeout=90000)
    page.wait_for_timeout(800)
    assert _size(page)[:2] == [w1, h1]                              # kept across a reload
    page.locator("#vGrip").dblclick()
    assert _size(page)[:2] == [w0, h0]                              # double-click: the default


def test_every_control_is_reachable_and_nothing_raises(page):
    for cid in CTRL:
        assert page.locator("#" + cid).count() == 1, cid
    for menu in ("menuLoad", "menuView"):
        page.click(f"#{menu} summary")
        assert page.locator(f"#{menu} .tb-pop").is_visible()
        page.click(f"#{menu} summary")
    page.click("#menuView summary")
    for cid in ("fbNames", "fbValues", "viewClean", "viewClean", "fbNames", "fbValues"):
        page.click("#" + cid)
    page.click("#menuView summary")
    for cid in ("measureBtn", "measureBtn", "recenterBtn", "fbHelp", "fbHelp", "fbAll", "fbNone"):
        page.click("#" + cid)
    assert not page.errors, page.errors


def test_a_bad_paste_leaves_the_molecule_alone(page):
    n = page.evaluate("nAtoms")
    for text in ("hello world", "2\nx\nQq 0 0 0\nH a b c", "3\nw\nO 0 0 0\nH 1 0 0"):
        page.evaluate("t => { window.prompt = () => t; }", text)
        page.click("#menuLoad summary"); page.click("#pasteBtn")
        assert page.evaluate("nAtoms") == n
        assert "unchanged" in page.inner_text("#extractStatus")
    page.evaluate("window.prompt = () => 'O 0 0 0\\nH 0.96 0 0\\nH -0.24 0.93 0'")   # no header line: still water
    page.click("#menuLoad summary"); page.click("#pasteBtn")
    page.wait_for_function("nAtoms === 3")
    assert not page.errors, page.errors
