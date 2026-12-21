"""Known-answer tests for the structure fixes: closed score by notes alone, clef octaves, part counts, voice split."""
import synth_choir as S
from scorescan import choir


def grand(chords=False, bars=3):
    """One part, two staves (G over F), two voices on each staff.  chords=True: the upper staff carries three-note chords."""
    up = {"v1": ["G4"] * 4, "v2": ["C4"] * 4}
    if chords:
        up = {"v1": ["G4"] * 4, "chord_lower": ["E4"] * 4, "v2": ["C4"] * 4}
    lo = {"v1": ["G3"] * 4, "v2": ["C3"] * 4}
    return S.score([{"name": "", "clef": ["G", "F"], "staves": 2, "measures": [{**up, "staff2": lo}] * bars}])


def test_lone_two_voice_grand_staff_is_a_closed_choir_when_no_words_were_found():
    lay = choir.decide(grand(), choir.Evidence(lyrics_under={0: False, 1: False}))
    assert lay.kind == "closed" and [v.name for v in lay.voices] == ["Soprano", "Alto", "Tenor", "Bass"]
    assert lay.accompaniment_slots == [] and any("assumed a choir" in n for n in lay.notes)


def test_grand_staff_with_chords_is_still_keyboard():
    lay = choir.decide(grand(chords=True), choir.Evidence(lyrics_under={0: False, 1: False}))
    assert lay.kind != "closed" and not lay.voices or all(v.role == "whole" for v in lay.voices)
    assert lay.accompaniment_slots == [0, 1]


def test_hint_piano_vocal_is_respected_for_the_lone_grand_staff():
    lay = choir.decide(grand(), choir.Evidence(lyrics_under={0: False, 1: False}), hint="piano-vocal")
    assert lay.kind == "single"


# ----------------------------------------------------------------------------- clefs and octaves
import numpy as np
from lxml import etree
from scorescan import clef


def open_four(tenor_clef, tenor_pitch="C5", tenor_name="Tenor"):
    q = lambda p: {"v1": [p] * 4, "stems": False}
    return S.score([
        {"name": "Soprano", "clef": "G", "measures": [q("A4")] * 3},
        {"name": "Alto", "clef": "G", "measures": [q("E4")] * 3},
        {"name": tenor_name, "clef": tenor_clef, "measures": [q(tenor_pitch)] * 3},
        {"name": "Bass", "clef": "F", "measures": [q("D3")] * 3}])


def fix(root, reader=None):
    ev = choir.Evidence(lyrics_under={i: True for i in range(4)})
    lay = choir.decide(root, ev)
    assert lay.kind == "open" and [v.name for v in lay.voices] == ["Soprano", "Alto", "Tenor", "Bass"]
    return lay, clef.fix_page(root, lay, reader)


def tenor_part(root):
    return root.findall("part")[2]


def test_tenor_in_plain_treble_sounds_an_octave_lower_and_carries_the_octave_clef():
    root = open_four("G", "C5")                 # written C5: a tenor sings it as C4 (MusicXML pitch = sounding pitch)
    lay, rep = fix(root)
    assert [(f.role, f.shift, f.octave_change) for f in rep.fixes] == [("Tenor", -12, -1)]
    assert clef.staff_pitches(tenor_part(root), 1) == [60] * 12                       # C4
    assert clef.staff_clef(tenor_part(root), 1) == ("G", -1)


def test_tenor_the_engine_already_read_as_g8_is_left_alone():
    root = open_four("G8", "C4")
    _, rep = fix(root)
    assert rep.fixes == [] and clef.staff_pitches(tenor_part(root), 1) == [60] * 12


def test_tenor_written_at_sounding_pitch_is_not_moved():
    root = open_four("G", "E3")                 # already in tenor range as written: nothing to shift
    _, rep = fix(root)
    assert rep.fixes == [] and clef.staff_pitches(tenor_part(root), 1) == [52] * 12


def test_sopranos_and_basses_are_never_shifted_by_range():
    root = open_four("G8", "C4")
    clef_pitches = [clef.staff_pitches(p, 1)[0] for p in root.findall("part")]
    clef.fix_page(root, choir.decide(root, choir.Evidence(lyrics_under={i: True for i in range(4)})), None)
    assert [clef.staff_pitches(p, 1)[0] for p in root.findall("part")] == clef_pitches


def staff_image(sp=16, with8=False, x0=60, curl=True):
    """A binary page: five staff lines, a treble-clef-like body with a curl, and optionally a small drawn '8' under it."""
    import cv2
    h, w = 20 * sp, 12 * sp
    img = np.zeros((h, w), np.uint8)
    top = 8 * sp
    for k in range(5):
        img[top + k * sp, x0 - 20:] = 255
    img[top - sp: top + 5 * sp, x0 + 2 * sp: x0 + 2 * sp + 3] = 255                      # the clef's stem
    cv2.ellipse(img, (x0 + 2 * sp, top + 5 * sp), (sp // 2, sp // 2), 0, 0, 360, 255, 2)   # its lower curl (about 1 space)
    cv2.rectangle(img, (x0 + int(1.3 * sp), top + 2 * sp), (x0 + int(2.8 * sp), top + 3 * sp), 255, 3)
    if with8:
        cx, cy = x0 + int(1.6 * sp), top + 4 * sp + int(2.3 * sp)
        cv2.circle(img, (cx, cy - int(0.35 * sp)), int(0.3 * sp), 255, 2)
        cv2.circle(img, (cx, cy + int(0.3 * sp)), int(0.4 * sp), 255, 2)
    return img, top, top + 4 * sp, x0


def test_octave_sign_found_under_the_clef():
    img, top, bottom, x0 = staff_image(with8=True)
    assert clef.octave_sign(img, top, bottom, x0) is True


def test_no_octave_sign_under_a_plain_clef():
    img, top, bottom, x0 = staff_image(with8=False)
    assert clef.octave_sign(img, top, bottom, x0) is False


def test_system_line_running_below_the_staff_is_not_an_eight():
    img, top, bottom, x0 = staff_image(with8=False)
    img[top:, x0 - 2: x0 + int(0.5 * 16)] = 255      # a thick system line from the staff down to the next one
    assert clef.octave_sign(img, top, bottom, x0) is False


def test_printed_eight_in_the_image_moves_a_staff_the_engine_wrote_at_written_pitch():
    """The 8 is printed under the third staff only; the engine wrote it as plain G, in a range that alone would not say tenor."""
    from scorescan import layout
    imgs = [staff_image(with8=(k == 2)) for k in range(4)]
    big = np.zeros((4 * imgs[0][0].shape[0], imgs[0][0].shape[1]), np.uint8)
    staves = []
    for k, (im, top, bottom, x0) in enumerate(imgs):
        off = k * im.shape[0]
        big[off:off + im.shape[0]] = im
        staves.append(layout.Staff([off + top + i * 16 for i in range(5)], x0, im.shape[1]))

    class Page:
        binary = big

    class Reader:
        page = Page
        systems = [staves]

    root = open_four("G", "G3", tenor_name="Tenor")     # G3 written: in tenor range already, only the image says "sing an octave down"
    _, rep = fix(root, Reader)
    assert [(f.role, f.shift, f.octave_change) for f in rep.fixes] == [("Tenor", -12, -1)]
    assert clef.staff_pitches(tenor_part(root), 1) == [43] * 12 and "printed 8" in rep.fixes[0].reason
    assert all(clef.staff_clef(p, 1) == ("G", 0) for p in root.findall("part")[:2])


def _reader_for(with8_by_staff):
    """A page image reader (just what ``fix_page`` needs) with a drawn clef per staff: ``True`` = an 8 under it."""
    from scorescan import layout
    imgs = [staff_image(with8=w) for w in with8_by_staff]
    big = np.vstack([im for im, *_ in imgs])
    staves = [layout.Staff([k * imgs[0][0].shape[0] + top + i * 16 for i in range(5)], x0, imgs[0][0].shape[1]) for k, (_im, top, _b, x0) in enumerate(imgs)]

    class Page:
        binary = big

    class Reader:
        page = Page
        systems = [staves]

    return Reader


def test_tenor_with_a_confidently_read_plain_treble_clef_is_not_moved_by_its_name():
    """Phone photo of a part named Tenor, plain G clef, no 8 under it (the reader's and the ground truth's notes are as printed): the octave rule leaves it."""
    root = open_four("G", "C5")
    _, rep = fix(root, _reader_for([False, False, False, False]))
    assert rep.fixes == [] and clef.staff_pitches(tenor_part(root), 1) == [72] * 12
    assert clef.staff_clef(tenor_part(root), 1) == ("G", 0)


def test_tenor_whose_clef_already_carries_the_octave_sign_is_never_moved_up():
    root = open_four("G8", "C5")                # sounding C5 under a G8 clef: high for a tenor, but the clef says so
    _, rep = fix(root)
    assert rep.fixes == [] and clef.staff_pitches(tenor_part(root), 1) == [72] * 12 and clef.staff_clef(tenor_part(root), 1) == ("G", -1)


# ----------------------------------------------------------------------------- mixed score: S A on one staff, T and B on their own


def test_one_staff_with_two_printed_names_is_split_and_one_name_staves_are_kept_whole():
    q = lambda hi, lo: {"v1": [hi] * 4, "v2": [lo] * 4}
    root = S.score([
        {"name": "", "clef": "G", "measures": [q("A4", "E4")] * 2},
        {"name": "", "clef": "G8", "measures": [{"v1": ["C4"] * 4, "stems": False}] * 2},
        {"name": "", "clef": "F", "measures": [{"v1": ["D3"] * 4, "stems": False}] * 2}])
    ev = choir.Evidence(labels={0: ["Soprano", "Alto"], 1: ["Tenor"], 2: ["Bass"]},
                        raw_labels={0: "Sopran Alt", 1: "Tenor", 2: "Bass"}, lyrics_under={0: True, 1: True, 2: True})
    lay = choir.decide(root, ev)
    assert [(v.name, v.role) for v in lay.voices] == [("Soprano", "upper"), ("Alto", "lower"), ("Tenor", "whole"), ("Bass", "whole")]
    plan = choir.apply(root, lay, ev)
    assert plan.names == ["Soprano", "Alto", "Tenor", "Bass"] and plan.kinds == ["voice"] * 4
    first = lambda i: [clef.staff_pitches(plan.root.findall("part")[i], 1)[0]]
    assert [first(i) for i in range(4)] == [[S.midi("A4")], [S.midi("E4")], [S.midi("C4")], [S.midi("D3")]]


# ----------------------------------------------------------------------------- an engine part that joined two voice staves


def joined_voices_score():
    """Soprano | one part with two treble staves (Alto 1 and Alto 2) | Tenor (G8) | Bass: five staves in four parts."""
    q = lambda p: {"v1": [p] * 4, "stems": False}
    root = S.score([
        {"name": "", "clef": "G", "measures": [q("A4")] * 2},
        {"name": "", "clef": ["G", "G"], "staves": 2, "measures": [{**q("E4"), "staff2": q("D4")}] * 2},
        {"name": "", "clef": "G8", "measures": [q("C4")] * 2},
        {"name": "", "clef": "F", "measures": [q("D3")] * 2}])
    return root


def test_joined_treble_staves_are_voices_not_a_keyboard_and_become_parts_of_their_own():
    root = joined_voices_score()
    ev = choir.Evidence(lyrics_under={i: False for i in range(5)})
    lay = choir.decide(root, ev)
    assert lay.kind == "open" and lay.accompaniment_slots == []
    assert [v.name for v in lay.voices] == ["Soprano", "Voice 2", "Voice 3", "Tenor", "Bass"]
    plan = choir.apply(root, lay, ev)
    assert plan.names == ["Soprano", "Voice 2", "Voice 3", "Tenor", "Bass"] and plan.slots == [[0], [1], [2], [3], [4]]
    firsts = [clef.staff_pitches(p, 1)[0] for p in plan.root.findall("part")]
    assert firsts == [S.midi(x) for x in ("A4", "E4", "D4", "C4", "D3")]
    assert all(choir.part_staves(p) == 1 for p in plan.root.findall("part"))
    # nothing lost, nothing moved: 2 bars x 4 notes in every part
    assert [len(clef.staff_pitches(p, 1)) for p in plan.root.findall("part")] == [8] * 5


def test_two_treble_staves_with_chords_and_a_wide_range_stay_a_keyboard_part():
    """A piano part whose left hand the engine read in treble clef: chords and a range over two octaves -> still keyboard."""
    wide = {"v1": ["C6", "C3", "C6", "C3"], "chord_lower": ["E5", "E2", "E5", "E2"], "stems": False}
    root = S.score([
        {"name": "", "clef": "G", "measures": [{"v1": ["A4"] * 4, "stems": False}] * 2},
        {"name": "", "clef": ["G", "G"], "staves": 2, "measures": [{**wide, "staff2": wide}] * 2}])
    lay = choir.decide(root, choir.Evidence(lyrics_under={0: True, 1: False, 2: False}))
    assert lay.accompaniment_slots == [1, 2]


def test_a_silent_staff_among_joined_voice_staves_does_not_make_the_part_a_keyboard():
    q = lambda p: {"v1": [p] * 4, "stems": False}
    rest = {"v1": [None] * 4, "stems": False}
    root = S.score([
        {"name": "", "clef": "G", "measures": [q("A4")] * 2},
        {"name": "", "clef": ["G", "G"], "staves": 2, "measures": [{**q("E4"), "staff2": rest}] * 2},
        {"name": "", "clef": "G8", "measures": [q("C4")] * 2},
        {"name": "", "clef": "F", "measures": [q("D3")] * 2}])
    lay = choir.decide(root, choir.Evidence(lyrics_under={i: False for i in range(5)}))
    assert lay.kind == "open" and lay.accompaniment_slots == []
