"""Audio check without ears: every listening preset is rendered offline in the browser (OfflineAudioContext through the
player's own `renderAudio`, i.e. the synthesiser and the mix that MP3 export uses) and the samples are measured.

For the hymn fixture and "my part" = Alto the test asserts, per preset:
  * the output is not silent (RMS, peak, no NaN);
  * the length matches the score: bars x bar length at the tempo, at 100 %, 60 % and 125 % (count-in off);
  * "only my part": at every sustained Alto note the energy at the *other voices'* fundamentals (those that are not a
    harmonic of the Alto's note) is a small fraction of the energy at the Alto's fundamental, while with everyone equal it is not;
  * "my part louder": the Alto's fundamental is stronger than with everyone equal and the others' weaker;
  * "without my part": the Alto's fundamental is gone.
Energy at a frequency = Goertzel over a Hann-windowed 0.3 s stretch inside one note (attack skipped).
"""
import functools
import http.server
import os
import socketserver
import threading
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import sync_playwright  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CHROMIUM = os.environ.get("CHROMIUM_PATH", "")
XML = ROOT / "tests" / "data" / "player" / "hail-jesu-christ.musicxml"

RENDER_JS = """
async ({ preset, myPart, scale }) => {
  const p = window.scorePlayer;
  p.voicesEl.querySelector(`[data-part="${myPart}"]`).click();
  p.hearSel.value = preset; p.hearSel.dispatchEvent(new Event("change"));           // the real controls
  p._setTempo(scale);
  const buf = await p.renderAudio({ countIn: false, scale });
  const sr = buf.sampleRate, L = buf.getChannelData(0), R = buf.getChannelData(1);
  let sum = 0, peak = 0, bad = 0, lastLoud = 0;
  const hop = Math.round(sr * 0.05);
  for (let i = 0; i < L.length; i++) { const v = L[i] + R[i]; if (!Number.isFinite(v)) bad++; sum += v * v; peak = Math.max(peak, Math.abs(v)); }
  for (let i = 0; i + hop < L.length; i += hop) { let e = 0; for (let k = 0; k < hop; k++) e += L[i + k] ** 2; if (Math.sqrt(e / hop) > 0.002) lastLoud = (i + hop) / sr; }
  const mono = new Float32Array(L.length); for (let i = 0; i < L.length; i++) mono[i] = 0.5 * (L[i] + R[i]);
  const hz = (m) => 440 * Math.pow(2, (m - 69) / 12);
  const goertzel = (t0, f) => {
    const n = Math.round(0.3 * sr), s0 = Math.round(t0 * sr); let s1 = 0, s2 = 0;
    const w = 2 * Math.PI * f / sr, c = 2 * Math.cos(w);
    for (let i = 0; i < n; i++) { const x = mono[s0 + i] * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1))); const s = x + c * s1 - s2; s2 = s1; s1 = s; }
    return Math.sqrt(s1 * s1 + s2 * s2 - c * s1 * s2) / n;
  };
  const sec = (tick) => p.secOfTick(tick) / scale;
  const mine = p.parts.find((x) => x.name === myPart), others = p.parts.filter((x) => x.kind === "voice" && x.name !== myPart);
  const rows = [];
  for (const n of mine.notes) {
    const a = sec(n.t0), b = sec(n.t1);
    if (b - a < 0.6 || n.pitch < 0) continue;
    const w0 = a + 0.2, w1 = w0 + 0.3;
    if (w1 > b - 0.05) continue;
    const fm = hz(n.pitch);
    const conc = [];
    for (const o of others) {
      const m = o.notes.find((q) => sec(q.t0) <= w0 - 0.05 && sec(q.t1) >= w1 + 0.05);
      if (!m) continue;
      const f = hz(m.pitch);
      const related = [1, 2, 3, 4, 5, 6].some((k) => Math.abs(f / (k * fm) - 1) < 0.06) || [2, 3, 4].some((k) => Math.abs(fm / (k * f) - 1) < 0.06) || Math.abs(m.pitch - n.pitch) < 2;
      if (!related) conc.push({ name: o.name, f, e: goertzel(w0, f) });
    }
    rows.push({ pitch: n.pitch, e_mine: goertzel(w0, fm), others: conc });
  }
  return { seconds: buf.length / sr, rms: Math.sqrt(sum / (2 * L.length)), peak, bad, lastLoud, rows,
           bars: p.measures.length, totalQ: p.totalQ, qbpm: p.qbpm(), meter: p.meter, scale, musicEnd: Math.max(...p.parts.map((x) => Math.max(...x.notes.map((q) => sec(q.t1))))) };
}
"""


@pytest.fixture(scope="module")
def player():
    class Q(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), functools.partial(Q, directory=str(ROOT)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=CHROMIUM if CHROMIUM and Path(CHROMIUM).exists() else None, args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required"])
        page = b.new_context(viewport={"width": 390, "height": 844}).new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{base}/static/score_player/demo.html?xml=/tests/data/player/hail-jesu-christ.musicxml")
        page.wait_for_selector(".sp-bar:not([hidden])", timeout=60000)
        yield page
        assert not errors, errors
        b.close()
    srv.shutdown()


@pytest.fixture(scope="module")
def renders(player):
    out = {}
    for preset in ("equal", "loud", "only", "without"):
        out[preset] = player.evaluate(RENDER_JS, {"preset": preset, "myPart": "Alto", "scale": 1.0})
    out["equal@60"] = player.evaluate(RENDER_JS, {"preset": "equal", "myPart": "Alto", "scale": 0.6})
    out["equal@125"] = player.evaluate(RENDER_JS, {"preset": "equal", "myPart": "Alto", "scale": 1.25})
    return out


@pytest.mark.parametrize("preset", ["equal", "loud", "only", "without"])
def test_every_preset_is_audible(renders, preset):
    r = renders[preset]
    assert r["bad"] == 0 and r["rms"] > 0.004 and r["peak"] > 0.03, {k: r[k] for k in ("rms", "peak", "bad")}


def xml_length():
    """(bars, quarter notes) of the first part, straight from the MusicXML (not from Verovio)."""
    from lxml import etree
    root = etree.parse(str(XML)).getroot()
    part = root.find("part")
    divisions, total, bars = 1, 0.0, 0
    for m in part.findall("measure"):
        bars += 1
        d = m.find("attributes/divisions")
        if d is not None:
            divisions = int(d.text)
        cur = longest = 0
        for e in m:
            if e.tag == "note" and e.find("chord") is None and e.find("grace") is None:
                cur += int(e.findtext("duration") or 0)
            elif e.tag == "backup":
                cur -= int(e.findtext("duration"))
            elif e.tag == "forward":
                cur += int(e.findtext("duration"))
            longest = max(longest, cur)
        total += longest / divisions
    return bars, total


@pytest.mark.parametrize("key,scale", [("equal", 1.0), ("equal@60", 0.6), ("equal@125", 1.25)])
def test_length_matches_tempo_and_bar_count(renders, key, scale):
    r = renders[key]
    from lxml import etree
    bars, quarters = xml_length()
    # Verovio's playback holds a fermata (the hymn has them): the player's length may exceed the written length by the holds
    ferm = len(etree.parse(str(XML)).getroot().find("part").findall(".//fermata"))
    assert r["bars"] == bars and 0 <= r["totalQ"] - quarters <= 4.0 * ferm + 0.5, (r["bars"], bars, r["totalQ"], quarters, ferm)
    want = r["totalQ"] * 60 / (r["qbpm"] * scale)                                                          # seconds of music at this tempo
    assert abs(r["musicEnd"] - want) / want < 0.03, (r["musicEnd"], want)
    assert want <= r["lastLoud"] <= want + 4.0, (r["lastLoud"], want)                                   # sound stops with the music (plus release)
    assert r["seconds"] >= r["lastLoud"] and r["seconds"] <= want + 8.0, (r["seconds"], want)
    # and the tempo really changes the length: 60 % is 1/0.6 as long as 100 %
    assert abs(renders["equal@60"]["lastLoud"] / renders["equal"]["lastLoud"] - 1 / 0.6) < 0.1


def _ratios(only, equal):
    """Per sustained Alto note: (others' energy / Alto's energy) for the two renders."""
    out = []
    for a, b in zip(only["rows"], equal["rows"]):
        assert a["pitch"] == b["pitch"]
        for o, q in zip(a["others"], b["others"]):
            out.append((o["e"] / max(a["e_mine"], 1e-9), q["e"] / max(b["e_mine"], 1e-9)))
    return out


def test_my_part_only_has_only_my_pitches(renders):
    rows = renders["only"]["rows"]
    assert len(rows) >= 8, "too few sustained alto notes to judge"
    pairs = _ratios(renders["only"], renders["equal"])
    assert len(pairs) >= 10, len(pairs)
    only_r = sorted(p[0] for p in pairs)
    equal_r = sorted(p[1] for p in pairs)
    median = lambda v: v[len(v) // 2]
    assert median(only_r) < 0.1 and only_r[int(0.9 * len(only_r))] < 0.35, only_r      # other voices' pitches: absent
    assert median(equal_r) > 0.4, equal_r                                                # ... and present when everyone plays (the test can fail)
    # the pitches of the Alto notes themselves are there
    assert all(r["e_mine"] > 1e-4 for r in rows), [r["e_mine"] for r in rows]


def test_my_part_loud_raises_my_level_and_lowers_the_others(renders):
    eq, lo = renders["equal"]["rows"], renders["loud"]["rows"]
    up = sorted(b["e_mine"] / a["e_mine"] for a, b in zip(eq, lo))
    assert up[len(up) // 2] > 1.2, up                                                    # the Alto's fundamental is stronger (median > +1.6 dB)
    pairs = _ratios(renders["loud"], renders["equal"])
    assert sorted(p[0] for p in pairs)[len(pairs) // 2] < 0.5 * sorted(p[1] for p in pairs)[len(pairs) // 2]   # others relative to mine fall by half


def test_without_my_part_removes_it(renders):
    eq, wo = renders["equal"]["rows"], renders["without"]["rows"]
    down = sorted(b["e_mine"] / a["e_mine"] for a, b in zip(eq, wo))
    assert down[len(down) // 2] < 0.2, down                                              # Alto fundamentals fall to a fifth or less
