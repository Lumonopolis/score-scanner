"""edit.js: the fixes on MusicXML (key-aware steps, sharp/flat, lengths, rests, removal, bar totals, undo by replay), with known answers."""
import functools
import http.server
import json
import os
import socketserver
import threading
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import sync_playwright  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CHROMIUM = os.environ.get("CHROMIUM_PATH", "")


def measure(notes_xml: str, fifths=0, beats=4, beat_type=4, div=1, attrs="", extra="", implicit=False):
    imp = ' implicit="yes"' if implicit else ""
    return (f'<?xml version="1.0"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>'
            f'<part id="P1"><measure number="1"{imp}><attributes><divisions>{div}</divisions><key><fifths>{fifths}</fifths></key>'
            f'<time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time><clef><sign>G</sign><line>2</line></clef>{attrs}</attributes>{notes_xml}</measure>{extra}</part></score-partwise>')


def n(step, octave, dur, typ, alter=None, extra=""):
    a = f"<alter>{alter}</alter>" if alter is not None else ""
    return f"<note><pitch><step>{step}</step>{a}<octave>{octave}</octave></pitch><duration>{dur}</duration><voice>1</voice><type>{typ}</type>{extra}</note>"


JS = """async ([xml, ops]) => {
  const E = await import('/static/score_player/edit.js');
  const r = E.build(xml, ops);
  const part = r.doc.querySelector('part');
  const notes = [...part.querySelector('measure').querySelectorAll('note')].map((x) => ({ id: x.getAttribute('id'), name: E.nameOf(x), dur: +x.querySelector('duration').textContent,
    type: x.querySelector('type')?.textContent, dots: x.querySelectorAll('dot').length, acc: x.querySelector('accidental')?.textContent || null, rest: !!x.querySelector('rest') }));
  const div = +part.querySelector('divisions').textContent;
  const first = notes[0]?.id;
  let fill = null; try { fill = first ? E.fill(r.doc, first, E.tag(E.parse(xml))) : null; } catch (e) { fill = String(e); }
  return { notes, div, dropped: r.dropped, kept: r.kept.length, fill, xml: E.serialize(r.doc, true), eventIds: E.eventsOfBar(part, 0).map((e) => e.id) };
}"""


@pytest.fixture(scope="module")
def page():
    class Q(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), functools.partial(Q, directory=str(ROOT)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=CHROMIUM if CHROMIUM and Path(CHROMIUM).exists() else None, args=["--no-sandbox"])
        p = b.new_page()
        p.goto(f"http://127.0.0.1:{srv.server_address[1]}/static/score_player/demo.html")
        yield p
        b.close()
    srv.shutdown()


def run(page, xml, ops=()):
    return page.evaluate(JS, [xml, list(ops)])


def four(div=1):
    """C D E B as quarter notes in a bar whose divisions value is ``div`` (a quarter lasts ``div``)."""
    return n("C", 4, div, "quarter") + n("D", 4, div, "quarter") + n("E", 4, div, "quarter") + n("B", 4, div, "quarter")


FOUR = four()


def test_step_follows_the_key_and_crosses_the_octave(page):
    r = run(page, measure(FOUR, fifths=1), [{"t": "step", "id": "sp3", "d": 1}, {"t": "step", "id": "sp2", "d": 1}, {"t": "step", "id": "sp0", "d": -1}])
    names = [x["name"] for x in r["notes"]]
    assert names == ["B3", "D4", "F♯4", "C5"]          # G major: the F up from E is F sharp; B up is C in the next octave; C down is B below
    assert r["dropped"] == 0 and r["kept"] == 3


def test_sharp_and_flat_toggle_relative_to_the_key(page):
    ops = [{"t": "acc", "id": "sp2", "a": 1}]
    r = run(page, measure(FOUR, fifths=2), ops)           # D major: F sharp and C sharp in the key; E is natural
    assert r["notes"][2]["name"] == "E♯4" and r["notes"][2]["acc"] == "sharp"
    r = run(page, measure(FOUR, fifths=2), ops + [{"t": "acc", "id": "sp2", "a": 1}])
    assert r["notes"][2]["name"] == "E4" and r["notes"][2]["acc"] is None      # the same button again: back to the key's note
    r = run(page, measure(FOUR, fifths=2), [{"t": "acc", "id": "sp2", "a": -1}])
    assert r["notes"][2]["name"] == "E♭4" and r["notes"][2]["acc"] == "flat"
    r = run(page, measure(FOUR, fifths=2), [{"t": "acc", "id": "sp0", "a": -1}])
    assert r["notes"][0]["name"] == "C♯4" and r["notes"][0]["acc"] is None     # a C read without its sharp in D major: "flat" is the other side of the key's C sharp, so it goes back to the key's note
    r = run(page, measure(n("F", 4, 4, "whole", 1), fifths=2), [{"t": "acc", "id": "sp0", "a": -1}])
    assert r["notes"][0]["name"] == "F4" and r["notes"][0]["acc"] == "natural"     # F sharp lowered in D major is F natural


def test_length_scales_divisions_and_the_bar_reports_what_is_missing(page):
    r = run(page, measure(FOUR, div=1))
    assert r["div"] == 4 and r["fill"]["ok"]                                      # divisions 1 became 4 so that a sixteenth fits
    r = run(page, measure(FOUR, div=1), [{"t": "len", "id": "sp1", "q": 0.5}])
    assert r["notes"][1]["dur"] == 2 and r["notes"][1]["type"] == "eighth"
    assert not r["fill"]["ok"] and r["fill"]["diff"] == 0.5 and r["fill"]["text"] == "The bar is short by an eighth note."
    r = run(page, measure(FOUR, div=1), [{"t": "len", "id": "sp1", "q": 3}])
    assert r["notes"][1]["type"] == "half" and r["notes"][1]["dots"] == 1 and r["fill"]["text"] == "The bar is over by a half note."
    r = run(page, measure(four(3), div=3), [{"t": "len", "id": "sp0", "q": 2}])
    assert r["div"] == 12 and r["notes"][0]["dur"] == 24 and r["notes"][1]["dur"] == 12     # an odd divisions value is scaled too


def test_add_rest_make_rest_and_remove(page):
    ops = [{"t": "len", "id": "sp3", "q": 0.5}, {"t": "addrest", "id": "sp3", "qs": [0.5], "nid": 100}]
    r = run(page, measure(four(2), div=2), ops)
    assert [x["rest"] for x in r["notes"]] == [False, False, False, False, True] and r["fill"]["ok"] and r["eventIds"][-1] == "spx100"
    r = run(page, measure(four(2), div=2), [{"t": "rest", "id": "sp1"}])
    assert r["notes"][1]["rest"] and r["notes"][1]["dur"] == 4 and r["fill"]["ok"]                 # a rest keeps the length
    r = run(page, measure(four(2), div=2), [{"t": "del", "id": "sp1"}])
    assert len(r["notes"]) == 3 and r["fill"]["diff"] == 1.0                                       # removing shortens the bar
    r = run(page, measure(four(2), div=2), [{"t": "addrest", "id": "sp0", "qs": [2, 1], "nid": 300}])
    assert [x["id"] for x in r["notes"][1:3]] == ["spx300", "spx301"] and r["fill"]["text"] == "The bar is over by a dotted half note."


def test_pickup_bar_keeps_its_own_length_and_a_bad_fix_is_refused(page):
    pickup = measure(n("A", 4, 1, "quarter"), implicit=True)
    r = run(page, pickup)
    assert r["fill"]["ok"]                                                                         # a pickup is not "short"
    r = run(page, pickup, [{"t": "len", "id": "sp0", "q": 2}])
    assert not r["fill"]["ok"] and "over by" in r["fill"]["text"]
    r = run(page, measure(n("A", 4, 4, "whole")), [{"t": "rest", "id": "sp0"}, {"t": "step", "id": "sp0", "d": 1}])
    assert r["dropped"] == 1 and r["kept"] == 1 and r["notes"][0]["rest"]                          # a rest cannot be moved: the op is dropped, not applied


def test_ops_replay_on_a_new_base_and_drop_what_no_longer_fits(page):
    base = measure(FOUR)
    ops = [{"t": "step", "id": "sp1", "d": 1}, {"t": "len", "id": "sp2", "q": 2}]
    r = run(page, base, ops)
    assert r["dropped"] == 0 and r["notes"][1]["name"] == "E4"
    shorter = measure(n("C", 4, 1, "quarter") + n("D", 4, 1, "quarter"))                           # the server read the bar again: two notes only
    r = run(page, shorter, ops)
    assert r["dropped"] == 1 and r["kept"] == 1 and r["notes"][1]["name"] == "E4"


def test_backup_after_a_voice_is_mended_when_the_voice_changes_length(page):
    two = (n("C", 5, 2, "half") + n("D", 5, 2, "half") + "<backup><duration>4</duration></backup>"
           + n("A", 3, 4, "whole").replace("<voice>1</voice>", "<voice>2</voice>"))
    r = run(page, measure(two, div=1), [{"t": "len", "id": "sp1", "q": 1}])
    flat = r["xml"].replace("\n", "").replace(" ", "")
    assert flat.count("<backup>") == 1 and "<backup><duration>12</duration></backup>" in flat      # voice 1 is now 2+1 quarters (divisions 1 -> 4): the backup moved with it


def test_excerpt_is_a_score_of_one_bar_with_clef_key_and_time(page):
    xml = page.evaluate("""async ([a]) => { const E = await import('/static/score_player/edit.js'); const d = E.tag(E.parse(a));
      return E.excerpt(d, 0, 0); }""", [measure(FOUR, fifths=-2, beats=3, beat_type=4)])
    assert "<fifths>-2</fifths>" in xml and "<beats>3</beats>" in xml and "<sign>G</sign>" in xml and 'id="sp0"' in xml and xml.count("<measure") == 1
