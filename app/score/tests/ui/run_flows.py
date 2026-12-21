"""Run the machine-readable UI flows (tests/ui/flows/*.json) headless with Playwright against the local app.

    python tests/ui/run_flows.py [--base http://127.0.0.1:7860] [flow ...]

Without --base the app is started on a free port (needs COPISTERIA_DIR etc.) and stopped afterwards. Screenshots go to
tests/ui/screenshots/<flow>-<name>.png; the result of every step is printed as JSON lines and returned.

Step vocabulary (key ``do``): goto{url,wait_for} screenshot{name} upload{selector,file} click{selector,mark} mark
wait_stage{stage,max_seconds} wait_text{selector,contains,timeout_ms} expect_text{selector,contains}
expect_attr{selector,attr,equals} expect_no_horizontal_scroll eval{js,equals|wait} fill{selector,value}
download{selector,save,min_bytes,magic,expect_part_names}; and, for the singer flows: tap{selector} (a touch tap on a phone,
a click on the desktop) select{selector,value} tap_bar{bar} (taps the middle of that bar on the score) tap_while{selector,while} tap_center{selector}
(scrolls the element to the middle of the screen, then taps it) expect_min_size{selector,min_w,min_h} (every visible match)
expect_visible{selector,visible} expect_inside{selector} (every visible match lies inside the viewport's width and its text is not
cut off) wait{ms}.  ``screenshot`` takes the viewport (what the singer sees, bottom bar included);
add "full_page": true for the whole page.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHROMIUM = os.environ.get("CHROMIUM_PATH", "")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_app(script: str = "app.py") -> tuple[subprocess.Popen, str]:
    """Start the app (or another launcher in this directory, e.g. ``tests/ui/stub_app.py`` for the flows that need no engine)."""
    port = free_port()
    env = {**os.environ, "PORT": str(port), "GRADIO_SERVER_NAME": "127.0.0.1", "OMP_NUM_THREADS": "2"}
    p = subprocess.Popen([sys.executable, str(ROOT / script)], cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    import urllib.request
    for _ in range(120):
        try:
            urllib.request.urlopen(base, timeout=2)
            return p, base
        except Exception:
            time.sleep(1)
    p.kill()
    raise RuntimeError("app did not start")


def run_flow(flow: dict, base: str, shots: Path = HERE / "screenshots") -> list[dict]:
    from playwright.sync_api import sync_playwright

    shots.mkdir(parents=True, exist_ok=True)
    results = []
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as dl:
        browser = pw.chromium.launch(executable_path=CHROMIUM if CHROMIUM and Path(CHROMIUM).exists() else None, args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"])
        kw = dict(viewport=flow["viewport"], accept_downloads=True)
        if flow.get("mobile"):
            kw.update(device_scale_factor=2, has_touch=True, is_mobile=True)
        ctx = browser.new_context(**kw)
        page = ctx.new_page()
        page.set_default_timeout(30000)
        clock = [time.time()]
        for i, st in enumerate(flow["steps"]):
            t0 = time.time()
            do = st["do"]
            detail = ""
            if do == "goto":
                page.goto(st["url"].format(base=base))
                page.wait_for_selector(st["wait_for"])
                page.wait_for_timeout(1500)
            elif do == "screenshot":
                page.screenshot(path=str(shots / f"{flow['name']}-{st['name']}.png"), full_page=bool(st.get("full_page")))
            elif do == "wait":
                page.wait_for_timeout(st["ms"])
            elif do == "tap":
                (page.tap if flow.get("mobile") else page.click)(st["selector"])
            elif do == "tap_while":   # tap until the condition no longer holds (at most 12 times): e.g. "Mark as checked" on every tinted bar
                for _ in range(12):
                    if not page.evaluate(st["while"]):
                        break
                    (page.tap if flow.get("mobile") else page.click)(st["selector"])
                    page.wait_for_timeout(400)
                assert not page.evaluate(st["while"]), f"{st['while']} still true after tapping {st['selector']}"
            elif do == "select":
                page.select_option(st["selector"], st["value"])
            elif do in ("tap_bar", "tap_center"):
                if do == "tap_bar":
                    sel = f".sp-score g.measure >> nth={st['bar'] - 1}"
                else:
                    sel = st["selector"]
                loc = page.locator(sel).first
                loc.evaluate("e => e.scrollIntoView({block: 'center'})")
                page.wait_for_timeout(700)
                bb = loc.bounding_box()
                x, y = bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2
                (page.touchscreen.tap if flow.get("mobile") else page.mouse.click)(x, y)
                page.wait_for_timeout(300)
            elif do == "expect_min_size":
                bad = page.evaluate("""([sel, w, h]) => [...document.querySelectorAll(sel)].filter((e) => e.getClientRects().length && getComputedStyle(e).visibility !== 'hidden')
                    .map((e) => { const r = e.getBoundingClientRect(); return [e.className || e.tagName, Math.round(r.width), Math.round(r.height)]; })
                    .filter(([, rw, rh]) => rw < w - 0.5 || rh < h - 0.5)""", [st["selector"], st.get("min_w", 44), st.get("min_h", 44)])
                n = page.evaluate("(sel) => [...document.querySelectorAll(sel)].filter((e) => e.getClientRects().length).length", st["selector"])
                assert n > 0 and not bad, f"{st['selector']}: {n} visible, too small: {bad}"
                detail = f"{n} targets >= {st.get('min_w', 44)}x{st.get('min_h', 44)}"
            elif do == "expect_inside":
                bad = page.evaluate("""(sel) => [...document.querySelectorAll(sel)].filter((e) => e.getClientRects().length && getComputedStyle(e).visibility !== 'hidden')
                    .map((e) => { const r = e.getBoundingClientRect(); return [String(e.className).slice(0, 40) || e.tagName, Math.round(r.left), Math.round(r.right), e.scrollWidth > e.clientWidth + 1]; })
                    .filter(([, l, r, cut]) => l < 0 || r > innerWidth || cut)""", st["selector"])
                assert not bad, f"{st['selector']}: outside the screen or cut off: {bad}"
            elif do == "expect_visible":
                v = page.locator(st["selector"]).first.is_visible()
                assert v == st.get("visible", True), f"{st['selector']} visible={v}"
            elif do == "upload":
                page.set_input_files(st["selector"], str(ROOT / st["file"]))
                page.wait_for_timeout(1500)
            elif do == "click":
                page.click(st["selector"])
                if st.get("mark"):
                    clock[0] = time.time()
            elif do == "mark":
                clock[0] = time.time()
            elif do == "wait_stage":
                # the in-browser player records which server message it received last (partial / page / final)
                page.wait_for_function("(st) => window.scorePlayer && (scorePlayer.events || []).some(e => e.kind === st)", arg=st["stage"], timeout=st.get("timeout_ms", 120000))
                secs = round(time.time() - clock[0], 2)
                if "max_seconds" in st:
                    assert secs <= st["max_seconds"], f"{st['stage']} arrived after {secs}s (limit {st['max_seconds']}s)"
                detail = f"{st['stage']} after {secs}s since the click"
            elif do == "wait_text":
                try:
                    page.wait_for_function("([s, t]) => (document.querySelector(s)||{innerText:''}).innerText.includes(t)",
                                           arg=[st["selector"], st["contains"]], timeout=st.get("timeout_ms", 30000))
                except Exception as e:  # say what the page shows instead
                    seen = page.evaluate("(s) => { const e = document.querySelector(s); return e ? e.innerText.slice(0, 400) : '(no such element)'; }", st["selector"])
                    raise AssertionError(f"{st['selector']} never contained {st['contains']!r}; it shows {seen!r}") from e
            elif do == "eval":
                if st.get("wait"):
                    page.wait_for_function(st["js"], timeout=st.get("timeout_ms", 20000))
                    detail = "ok"
                else:
                    v = page.evaluate(st["js"])
                    assert v == st["equals"], f"{st['js']} -> {v!r}, expected {st['equals']!r}"
                    detail = repr(v)
            elif do == "fill":
                page.fill(st["selector"], st["value"])
            elif do == "download":
                with page.expect_download(timeout=st.get("timeout_ms", 60000)) as d:
                    page.click(st["selector"])
                dest = Path(dl) / st["save"]
                d.value.save_as(dest)
                data = dest.read_bytes()
                assert len(data) >= st.get("min_bytes", 1), f"{st['save']} only {len(data)} bytes"
                assert data.startswith(st["magic"].encode()) if "magic" in st else True, data[:8]
                if st.get("expect_part_names"):
                    from lxml import etree
                    root = etree.fromstring(data)
                    names = [e.findtext("part-name") for e in root.iter("score-part")]
                    assert names == st["expect_part_names"], names
                if st.get("notes"):   # the fixes are in the file: [{"part", "measure", "index", "step", "octave", "quarters"}]
                    from lxml import etree
                    root = etree.fromstring(data)
                    assert b'id="sp' not in data, "the editor's note ids leaked into the download"
                    for want in st["notes"]:
                        part = root.findall("part")[want["part"]]
                        div = float(part.find(".//divisions").text)
                        n = part.findall("measure")[want["measure"] - 1].findall("note")[want["index"]]
                        got = {"step": n.findtext("pitch/step"), "octave": int(n.findtext("pitch/octave") or 0), "quarters": int(n.findtext("duration")) / div}
                        assert all(got[k] == want[k] for k in want if k in got), f"{st['save']}: {want} but the file has {got}"
                    detail += " notes ok"
                detail = f"{len(data)} bytes" + (" " + detail if detail else "")
            elif do == "expect_text":
                txt = page.inner_text(st["selector"])
                assert st["contains"] in txt, f"{st['selector']} text {txt!r} lacks {st['contains']!r}"
            elif do == "expect_attr":
                v = page.get_attribute(st["selector"], st["attr"])
                assert v == st["equals"], f"{st['selector']}[{st['attr']}]={v!r}"
            elif do == "expect_no_horizontal_scroll":
                sw, cw = page.evaluate("[document.documentElement.scrollWidth, document.documentElement.clientWidth]")
                assert sw <= cw + 1, f"horizontal scroll: scrollWidth {sw} > clientWidth {cw}"
                detail = f"{sw}<={cw}"
            else:
                raise ValueError(f"unknown step {do}")
            results.append({"flow": flow["name"], "step": i, "do": do, "ok": True, "seconds": round(time.time() - t0, 1), "detail": detail})
            print(json.dumps(results[-1]), flush=True)
        browser.close()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--script", default="app.py", help="launcher to start when --base is not given (tests/ui/stub_app.py: no engine needed)")
    ap.add_argument("flows", nargs="*", default=["desktop", "mobile"])
    a = ap.parse_args()
    proc = None
    base = a.base
    if not base:
        proc, base = start_app(a.script)
    try:
        for name in a.flows:
            run_flow(json.loads((HERE / "flows" / f"{name}.json").read_text()), base)
    finally:
        if proc:
            proc.terminate()


if __name__ == "__main__":
    main()
