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


COUNT_IN_BEATS_JS = """
async () => {
  const p = window.scorePlayer;
  await p._setLoop({ on: true, a: 9, b: 12 });
  p._setTempo(0.75);
  const afterLoop = {
    click: p.debug().click,
    patch: p.audio.synth.midiChannels?.[9]?.patch || null,
  };
  await p._setLoop({ on: false, a: 1, b: p.measures.length });
  p._setTempo(1.0);
  const buf = await p.renderAudio({ countIn: true, scale: 1.0 });
  const sr = buf.sampleRate, L = buf.getChannelData(0), R = buf.getChannelData(1);
  const beatSec = p._beatLength() * 60 / p.qbpm();
  const analyze = (mono, startTimes, rate) => startTimes.map((t0) => {
    const s0 = Math.max(0, Math.round(t0 * rate));
    const n400 = Math.round(0.4 * rate), n50 = Math.round(0.05 * rate);
    const n150 = Math.round(0.15 * rate), n350 = Math.round(0.35 * rate), n80 = Math.round(0.08 * rate);
    let pk = 0, eEarly = 0, eLate = 0;
    for (let i = 0; i < n400 && s0 + i < mono.length; i++) pk = Math.max(pk, Math.abs(mono[s0 + i]));
    for (let i = 0; i < n50 && s0 + i < mono.length; i++) eEarly += mono[s0 + i] ** 2;
    for (let i = n150; i < n350 && s0 + i < mono.length; i++) eLate += mono[s0 + i] ** 2;
    // DFT peak over 250-1400 Hz in 12.5 Hz bins (80 ms Hann window)
    let bestF = 0, bestE = -1;
    for (let f = 250; f <= 1400; f += 12.5) {
      let s1 = 0, s2 = 0;
      const w = 2 * Math.PI * f / rate, c = 2 * Math.cos(w);
      for (let i = 0; i < n80 && s0 + i < mono.length; i++) {
        const x = mono[s0 + i] * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n80 - 1)));
        const s = x + c * s1 - s2; s2 = s1; s1 = s;
      }
      const mag = Math.sqrt(Math.max(0, s1 * s1 + s2 * s2 - c * s1 * s2));
      if (mag > bestE) { bestE = mag; bestF = f; }
    }
    return { pk, fPeak: bestF, decay: Math.sqrt(eLate / Math.max(1, n350 - n150)) / Math.max(1e-9, Math.sqrt(eEarly / Math.max(1, n50))) };
  });
  const offMono = new Float32Array(Math.min(L.length, Math.round(sr * 3.5)));
  for (let i = 0; i < offMono.length; i++) offMono[i] = 0.5 * (L[i] + R[i]);
  const offline = analyze(offMono, [0, 1, 2, 3].map((k) => k * beatSec), sr);

  // Also tap the LIVE AudioWorklet output right after a loop reload + 70% tempo change,
  // measuring beat-to-beat spacing AND the first music note landing one beat after beat 4.
  p.setSoundMode("all-piano");
  await p.queue;
  await p._setLoop({ on: true, a: 9, b: 12 });
  p._setTempo(0.70);
  const a = p.audio, c = a.ctx;
  await c.resume();
  const src = `registerProcessor("tapClickTest", class extends AudioWorkletProcessor {
    process([i]) { if (i.length) this.port.postMessage([currentFrame, i[0], i[i.length-1]]); return true; }
  })`;
  const url = URL.createObjectURL(new Blob([src], { type: "text/javascript" }));
  await c.audioWorklet.addModule(url); URL.revokeObjectURL(url);
  const node = new AudioWorkletNode(c, "tapClickTest");
  const blocks = [];
  node.port.onmessage = (e) => blocks.push(e.data);
  a.analyser.connect(node); node.connect(c.destination);
  p.countIn = true;
  await p.play();
  const t0 = performance.now();
  while (!p.counting && performance.now() - t0 < 3000) await new Promise((r) => setTimeout(r, 20));
  const duringPatch = a.synth.midiChannels?.[9]?.patch || null;
  while (p.counting && performance.now() - t0 < 8000) await new Promise((r) => setTimeout(r, 20));
  await new Promise((r) => setTimeout(r, 400));
  p.pause();
  node.disconnect();
  const b0 = blocks[0][0], len = blocks.at(-1)[0] + 128 - b0;
  const liveMono = new Float32Array(len);
  for (const [t, l, r] of blocks) for (let i = 0; i < l.length; i++) liveMono[t - b0 + i] = 0.5 * (l[i] + r[i]);
  const liveBeatSec = p._seqBeatSec / p.scale;
  let first = 0;
  for (let i = 0; i < liveMono.length; i++) if (Math.abs(liveMono[i]) > 0.015) { first = i / c.sampleRate; break; }
  const liveOnsets = [];
  for (let k = 0; k < 5; k++) {
    const lo = Math.max(0, Math.round((first + (k - 0.25) * liveBeatSec) * c.sampleRate));
    const hi = Math.min(liveMono.length, Math.round((first + (k + 0.25) * liveBeatSec) * c.sampleRate));
    let pk = 0;
    for (let i = lo; i < hi; i++) pk = Math.max(pk, Math.abs(liveMono[i]));
    const thr = Math.max(0.008, 0.08 * pk);
    for (let i = lo; i < hi; i++) if (Math.abs(liveMono[i]) > thr) { liveOnsets.push(i / c.sampleRate); break; }
  }
  const live = analyze(liveMono, [0, 1, 2, 3].map((k) => first + k * liveBeatSec), c.sampleRate);
  p.setSoundMode("voice");
  await p.queue;
  await p._setLoop({ on: false, a: 1, b: p.measures.length });
  p._setTempo(1.0);
  return { afterLoop, duringPatch, offline, live, liveOnsets, liveBeatSec };
}
"""


def test_count_in_stays_dry_woodblock_with_high_downbeat_after_loop_and_tempo(player):
    assert player.evaluate("scorePlayer.audio.instBuffer === null")              # choir score never fetches instruments.sf3
    res = player.evaluate(COUNT_IN_BEATS_JS)
    assert res["afterLoop"]["click"]["ch"] == 9
    assert res["afterLoop"]["click"]["liveDrum"] is True and res["afterLoop"]["click"]["liveProgram"] == 0
    assert res["afterLoop"]["patch"]["isGMGSDrum"] is True and res["afterLoop"]["patch"]["name"] == "Standard"
    assert res["duringPatch"]["isGMGSDrum"] is True and res["duringPatch"]["name"] == "Standard"
    onsets = res["liveOnsets"]
    assert len(onsets) == 5, onsets
    gaps_ms = [(onsets[k + 1] - onsets[k]) * 1000.0 for k in range(4)]
    want_ms = res["liveBeatSec"] * 1000.0
    assert all(abs(g - want_ms) <= 5.0 for g in gaps_ms), (gaps_ms, want_ms)   # <= 5 ms beat-to-beat AND beat 4 -> first music note
    for label in ("offline", "live"):
        beats = res[label]
        assert len(beats) == 4, (label, beats)
        assert all(b["pk"] > 0.12 for b in beats), (label, beats)
        assert all(b["decay"] < 0.12 for b in beats), (label, beats)            # dry percussive woodblock, not sustained piano
        assert beats[0]["fPeak"] > beats[1]["fPeak"] + 100, (label, beats)      # beat 1 strictly higher (~750 Hz vs ~562 Hz)
        assert all(abs(beats[k]["fPeak"] - beats[1]["fPeak"]) <= 25 for k in (2, 3)), (label, beats)


def test_viola_and_instrumental_scores_use_real_instruments_not_voice_oohs(player):
    import gzip

    viola_gz = ROOT / "tests" / "data" / "gregology_photo" / "o2-stand-01.app.musicxml.gz"
    viola_xml = gzip.open(viola_gz, "rb").read().decode("utf-8")
    multi_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <score-partwise version="3.1"><part-list>
      <score-part id="P1"><part-name>Viola</part-name></score-part>
      <score-part id="P2"><part-name>Violin</part-name></score-part>
      <score-part id="P3"><part-name>Cello</part-name></score-part>
      <score-part id="P4"><part-name>Double Bass</part-name></score-part>
      <score-part id="P5"><part-name>Treble staff</part-name></score-part>
      <score-part id="P6"><part-name>Bass staff</part-name></score-part>
      <score-part id="P7"><part-name>Part 7</part-name></score-part>
      <score-part id="P8"><part-name>Staff 8</part-name></score-part>
      <score-part id="P9"><part-name>Staff 9</part-name></score-part>
    </part-list>""" + "".join(
        f"""<part id="P{i}"><measure number="1"><attributes><divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>{sign}</sign><line>{line}</line></clef></attributes>
        <note><pitch><step>{step}</step><octave>{octv}</octave></pitch><duration>4</duration><type>whole</type>
        {"<lyric number='1'><text>la</text></lyric>" if lyr else ""}</note></measure>
        <measure number="2">{"<attributes><clef><sign>C</sign><line>3</line></clef></attributes>" if later_c3 else ""}
        <note><pitch><step>{step}</step><octave>{octv}</octave></pitch><duration>4</duration><type>whole</type></note></measure></part>"""
        for i, (sign, line, step, octv, lyr, later_c3) in enumerate([
            ("C", 3, "C", 4, False, False), ("G", 2, "G", 4, False, False), ("F", 4, "C", 3, False, False),
            ("F", 4, "E", 2, False, False), ("G", 2, "E", 4, False, False), ("F", 4, "G", 2, False, False),
            ("G", 2, "A", 4, True, False), ("C", 4, "C", 4, False, False), ("F", 4, "C", 3, False, True),
        ], start=1)
    ) + "</score-partwise>"

    res = player.evaluate("""async ({ violaXml, multiXml }) => {
      const p = window.scorePlayer;
      await p.audio.ctx.resume();
      await p.update(multiXml, "multi");
      await new Promise((r) => setTimeout(r, 80));
      const multi = p.debug().parts.map((x) => ({
        name: x.name, program: x.program,
        liveProg: p.audio.synth.midiChannels?.[x.ch]?.patch?.program,
        liveName: p.audio.synth.midiChannels?.[x.ch]?.patch?.name,
      }));
      await p.update(violaXml, "viola");
      await new Promise((r) => setTimeout(r, 80));
      const violaPart = p.debug().parts[0];
      const violaPatch = p.audio.synth.midiChannels?.[violaPart.ch]?.patch || null;
      const buf = await p.renderAudio({ countIn: false, scale: 1.0 });
      const L = buf.getChannelData(0), R = buf.getChannelData(1);
      let sum = 0, pk = 0, bad = 0;
      for (let i = 0; i < L.length; i++) {
        const v = 0.5 * (L[i] + R[i]);
        if (!Number.isFinite(v)) bad++;
        sum += v * v; pk = Math.max(pk, Math.abs(v));
      }
      p.setSoundMode("all-piano");
      await p.queue;
      const pianoProg = p.debug().parts[0].program;
      p.setSoundMode("voice");
      await p.queue;
      const backProg = p.debug().parts[0].program;
      return { multi, violaPart, violaPatch, rms: Math.sqrt(sum / L.length), peak: pk, bad, pianoProg, backProg, instLoaded: p.audio.instBuffer !== null };
    }""", {"violaXml": viola_xml, "multiXml": multi_xml})

    assert res["instLoaded"] is True

    assert [(x["name"], x["program"], x["liveProg"]) for x in res["multi"]] == [
        ("Viola", 41, 41),
        ("Violin", 40, 40),
        ("Cello", 42, 42),
        ("Double Bass", 43, 43),
        ("Treble staff", 0, 0),
        ("Bass staff", 0, 0),
        ("Part 7", 53, 53),
        ("Staff 8", 0, 0),
        ("Staff 9", 0, 0),
    ], res["multi"]
    assert res["violaPart"]["clef"] == "C3" and res["violaPart"]["program"] == 41
    assert res["violaPatch"]["program"] == 41 and res["violaPatch"]["name"] == "Viola"
    assert res["bad"] == 0 and res["rms"] > 0.005 and res["peak"] > 0.05
    assert res["pianoProg"] == 0 and res["backProg"] == 41


def test_leading_rest_and_pickup_bar_timing_and_no_phantom_count_in(player):
    """Covers three exact timing invariants on live AudioWorklet output:
    1) Choir with count-in OFF never flashes phantom counting=true at Play or loop toggle.
    2) Real Viola o2-stand-01 (opening quarter rest at 90 BPM = 667 ms) with count-in OFF keeps the rest silent and advances currentQ smoothly.
    3) Leading-rest score (count-in + rest -> first note) and pickup-bar score (count-in -> pickup -> bar 2) land within <= 5 ms on the AudioWorklet clock."""
    import gzip

    choir_xml = XML.read_text()
    viola_xml = gzip.open(ROOT / "tests" / "data" / "gregology_photo" / "o2-stand-01.app.musicxml.gz", "rb").read().decode("utf-8")
    rest_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
    <part id="P1"><measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <direction><sound tempo="120"/></direction>
      <note><rest/><duration>1</duration><type>quarter</type></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>
    </measure></part></score-partwise>"""
    pickup_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
    <part id="P1">
      <measure number="0" implicit="yes"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
        <direction><sound tempo="120"/></direction>
        <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type></note>
      </measure>
      <measure number="1">
        <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><type>half</type></note>
        <note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><type>half</type></note>
      </measure>
    </part></score-partwise>"""

    res = player.evaluate("""async ({ choirXml, violaXml, restXml, pickupXml }) => {
      const p = window.scorePlayer, a = p.audio, c = a.ctx;
      await c.resume();
      const src = `registerProcessor("tapRestPickup", class extends AudioWorkletProcessor {
        process([i]) { if (i.length) this.port.postMessage([currentFrame, i[0], i[i.length-1]]); return true; }
      })`;
      const url = URL.createObjectURL(new Blob([src], { type: "text/javascript" }));
      await c.audioWorklet.addModule(url); URL.revokeObjectURL(url);

      // 1) Choir with count-in OFF: zero phantom counting=true frames on Play and loop toggle.
      await p.update(choirXml, "choir");
      p.seekBar(1);
      await p._setCountIn(false);
      let phantomPlay = 0, phantomLoop = 0;
      const poll = (fn) => new Promise((resolve) => {
        let n = 0;
        const iv = setInterval(() => { fn(); if (++n >= 30) { clearInterval(iv); resolve(); } }, 10);
      });
      const playP = p.play();
      await poll(() => { if (p.counting) phantomPlay++; });
      await playP;
      const loopP = p._setLoop({ on: true, a: 9, b: 12 });
      await poll(() => { if (p.counting) phantomLoop++; });
      await loopP;
      p.pause();
      await p._setLoop({ on: false, a: 1, b: p.measures.length });

      async function record(xml, countIn, waitMs) {
        await p._setCountIn(countIn);
        await p.update(xml, "case");
        p.seekBar(1);
        await new Promise((r) => setTimeout(r, 600)); // drain any previous reverb tail
        const node = new AudioWorkletNode(c, "tapRestPickup");
        const blocks = [];
        node.port.onmessage = (e) => blocks.push(e.data);
        a.analyser.connect(node); node.connect(c.destination);
        const qs = [];
        const iv = setInterval(() => qs.push(p.currentQ()), 40);
        await p.play();
        await new Promise((r) => setTimeout(r, waitMs));
        clearInterval(iv);
        p.pause();
        node.disconnect();
        const b0 = blocks[0][0], len = blocks.at(-1)[0] + 128 - b0;
        const mono = new Float32Array(len);
        for (const [t, l, r] of blocks) for (let i = 0; i < l.length; i++) mono[t - b0 + i] = 0.5 * (l[i] + r[i]);
        return { mono, sr: c.sampleRate, qs };
      }

      const onsetNear = (mono, sr, targetSec, winSec = 0.14) => {
        const lo = Math.max(0, Math.round((targetSec - winSec) * sr));
        const hi = Math.min(mono.length, Math.round((targetSec + winSec) * sr));
        let pk = 0;
        for (let i = lo; i < hi; i++) pk = Math.max(pk, Math.abs(mono[i]));
        const thr = Math.max(0.005, 0.06 * pk);
        for (let i = lo; i < hi; i++) if (Math.abs(mono[i]) > thr) return i / sr;
        return -1;
      };
      const rmsRange = (mono, sr, aSec, bSec) => {
        const i0 = Math.max(0, Math.round(aSec * sr)), i1 = Math.min(mono.length, Math.round(bSec * sr));
        let s = 0;
        for (let i = i0; i < i1; i++) s += mono[i] * mono[i];
        return Math.sqrt(s / Math.max(1, i1 - i0));
      };

      // 2) Real Viola o2-stand-01 with count-in OFF: 667 ms quarter rest preserved + smooth currentQ.
      const vRec = await record(violaXml, false, 1500);
      let vFirstMs = -1;
      for (let i = 0; i < vRec.mono.length; i++) if (Math.abs(vRec.mono[i]) > 0.004) { vFirstMs = i * 1000 / vRec.sr; break; }
      let vMaxJump = 0;
      for (let i = 1; i < vRec.qs.length; i++) vMaxJump = Math.max(vMaxJump, vRec.qs[i] - vRec.qs[i - 1]);

      // 3a) Leading quarter rest (500 ms @ 120 BPM) with count-in ON (2000 ms): first note at click1 + 2500 ms (<= 5 ms).
      const rRec = await record(restXml, true, 3200);
      let rFirst = 0;
      for (let i = 0; i < rRec.mono.length; i++) if (Math.abs(rRec.mono[i]) > 0.01) { rFirst = i / rRec.sr; break; }
      const rClicks = [0, 0.5, 1.0, 1.5].map((dt) => onsetNear(rRec.mono, rRec.sr, rFirst + dt));
      const rRestRms = rmsRange(rRec.mono, rRec.sr, rFirst + 2.05, rFirst + 2.45);
      const rNote1 = onsetNear(rRec.mono, rRec.sr, rFirst + 2.5);

      // 3b) Pickup bar (1 quarter @ 120 BPM) with count-in ON (2000 ms): pickup at click1 + 2000 ms (<= 5 ms).
      const pRec = await record(pickupXml, true, 2900);
      let pFirst = 0;
      for (let i = 0; i < pRec.mono.length; i++) if (Math.abs(pRec.mono[i]) > 0.01) { pFirst = i / pRec.sr; break; }
      const pClicks = [0, 0.5, 1.0, 1.5].map((dt) => onsetNear(pRec.mono, pRec.sr, pFirst + dt));
      const pPickup = onsetNear(pRec.mono, pRec.sr, pFirst + 2.0);

      await p._setCountIn(true);
      return {
        phantomPlay, phantomLoop,
        vRmsEarly: rmsRange(vRec.mono, vRec.sr, 0, 0.55),
        vRmsAfter: rmsRange(vRec.mono, vRec.sr, 0.7, 1.4),
        vFirstMs, vMaxJump, vQFinal: vRec.qs.at(-1) || 0,
        rClicks, rRestRms, rNote1,
        pClicks, pPickup,
      };
    }""", {"choirXml": choir_xml, "violaXml": viola_xml, "restXml": rest_xml, "pickupXml": pickup_xml})

    assert res["phantomPlay"] == 0 and res["phantomLoop"] == 0, res
    assert res["vRmsEarly"] < 1e-3 and 620.0 <= res["vFirstMs"] <= 740.0, res
    assert res["vRmsAfter"] > 0.008 and res["vMaxJump"] < 0.35 and res["vQFinal"] > 1.5, res

    # Leading-rest count-in: 4 clicks at 500 ms (<= 5 ms), silent 500 ms rest, first note at count-in + rest = 2500 ms (<= 5 ms).
    rc = res["rClicks"]
    assert all(abs((rc[k + 1] - rc[k]) * 1000.0 - 500.0) <= 5.0 for k in range(3)), rc
    assert res["rRestRms"] < 2e-3, res["rRestRms"]
    assert abs((res["rNote1"] - rc[0]) * 1000.0 - 2500.0) <= 5.0, (rc, res["rNote1"])

    # Pickup bar count-in: 4 clicks at 500 ms (<= 5 ms), pickup note lands at count-in = 2000 ms (<= 5 ms).
    pc = res["pClicks"]
    assert all(abs((pc[k + 1] - pc[k]) * 1000.0 - 500.0) <= 5.0 for k in range(3)), pc
    assert abs((res["pPickup"] - pc[0]) * 1000.0 - 2000.0) <= 5.0, (pc, res["pPickup"])
