// Quick fixes on a MusicXML score, for the player.  Pure functions on a DOM Document; no rendering, no audio.
//
// The score the server sent is the *base*.  A fix is a small record (an "op") that names a note by its id; the working
// score is the base with the list of ops applied in order.  Undo drops the last op and applies the rest again, and a
// new base from the server (the page was read further, the words arrived) takes the same ops again.
//
// Notes are named "sp<N>" (N = position among all <note> elements of the base, in document order); a rest an op adds
// is named by the op ("spx<K>").  Verovio keeps a MusicXML note's id as the id of its svg element, which is what lets
// the player find the note a finger touched.
export const LENGTHS = [
  { q: 6, label: "Dotted whole", type: "whole", dots: 1 }, { q: 4, label: "Whole", type: "whole", dots: 0 }, { q: 3, label: "Dotted half", type: "half", dots: 1 },
  { q: 2, label: "Half", type: "half", dots: 0 }, { q: 1.5, label: "Dotted quarter", type: "quarter", dots: 1 }, { q: 1, label: "Quarter", type: "quarter", dots: 0 },
  { q: 0.75, label: "Dotted eighth", type: "eighth", dots: 1 }, { q: 0.5, label: "Eighth", type: "eighth", dots: 0 }, { q: 0.25, label: "Sixteenth", type: "16th", dots: 0 },
];
const LETTERS = "CDEFGAB";
const SHARPS = "FCGDAEB", FLATS = "BEADGCF";
const ACC = { "-2": "flat-flat", "-1": "flat", "0": "natural", "1": "sharp", "2": "double-sharp" };
const TAGGED = /^spx?\d+$/;

export class EditError extends Error {}

export function parse(xml) {
  const doc = new DOMParser().parseFromString(xml, "application/xml");
  const err = doc.querySelector("parsererror");
  if (err) throw new EditError("the MusicXML could not be read: " + err.textContent.slice(0, 120));
  if (!doc.querySelector("score-partwise")) throw new EditError("only score-partwise MusicXML can be edited");
  return doc;
}
export function serialize(doc, clean = false) {
  let s = new XMLSerializer().serializeToString(doc);
  if (clean) s = s.replace(/(<note\b[^>]*?)\s+id="spx?\d+"/g, "$1");
  return /^<\?xml/.test(s) ? s : '<?xml version="1.0" encoding="UTF-8"?>\n' + s;
}

const kids = (e, name) => [...e.children].filter((c) => c.tagName === name);
const kid = (e, name) => [...e.children].find((c) => c.tagName === name) || null;
const num = (e, name, d = 0) => { const k = kid(e, name); return k ? parseFloat(k.textContent) : d; };
function make(doc, name, text) { const e = doc.createElement(name); if (text != null) e.textContent = String(text); return e; }
const parts = (doc) => [...doc.querySelectorAll("score-partwise > part")];

/** Name every <note> that has no editor id yet, and give every part a divisions value that holds a sixteenth (a multiple of 4). */
export function tag(doc) {
  let i = 0;
  for (const n of doc.querySelectorAll("part > measure > note")) { if (!TAGGED.test(n.getAttribute("id") || "")) n.setAttribute("id", "sp" + i); i++; }
  for (const p of parts(doc)) {   // scale the durations of the part so that every divisions value is a multiple of 4 (the music is unchanged)
    let div = 1;
    for (const m of kids(p, "measure")) {
      const decl = kids(m, "attributes").flatMap((x) => kids(x, "divisions"));
      if (decl.length) div = parseFloat(decl[decl.length - 1].textContent);
      const f = 4 / gcd(div, 4);
      if (f === 1) continue;
      for (const e of m.children) {
        if (e.tagName === "note" || e.tagName === "backup" || e.tagName === "forward") { const d = kid(e, "duration"); if (d) d.textContent = String(parseFloat(d.textContent) * f); }
      }
      for (const d of decl) d.textContent = String(parseFloat(d.textContent) * f);
    }
  }
  typeRests(doc);
  return doc;
}

// A rest without <type> is drawn and played by Verovio as a rest of the whole bar: a half rest read from a page (the readers
// write none) stretched its bar to 14 quarters in a 4/2 hymn, with 2 s of silence.  Each such rest gets the type its length
// names; a rest as long as the bar keeps none (it is the bar's rest), and a length with no single type is left as it is.
const REST_TYPES = [[8, "breve", 0], [6, "whole", 1], [4, "whole", 0], [3, "half", 1], [2, "half", 0], [1.5, "quarter", 1], [1, "quarter", 0],
  [0.75, "eighth", 1], [0.5, "eighth", 0], [0.375, "16th", 1], [0.25, "16th", 0], [0.125, "32nd", 0]];
function typeRests(doc) {
  for (const p of parts(doc)) {
    let div = 1, bar = 4;
    for (const m of kids(p, "measure")) {
      for (const a of kids(m, "attributes")) {
        const d = kid(a, "divisions"); if (d) div = parseFloat(d.textContent);
        const t = kid(a, "time"); if (t) bar = (parseInt(kid(t, "beats")?.textContent || "4", 10) || 4) * 4 / (parseInt(kid(t, "beat-type")?.textContent || "4", 10) || 4);
      }
      for (const n of kids(m, "note")) {
        const r = kid(n, "rest");
        if (!r || kid(n, "type") || r.getAttribute("measure") === "yes") continue;
        const q = num(n, "duration") / div, t = REST_TYPES.find(([x]) => Math.abs(x - q) < 1e-6);
        if (!t || Math.abs(q - bar) < 1e-6) continue;
        const type = make(doc, "type", t[1]);
        (kid(n, "voice") || kids(n, "tie").pop() || kid(n, "duration")).after(type);
        if (t[2]) type.after(make(doc, "dot"));
      }
    }
  }
}
function gcd(a, b) { a = Math.round(a); b = Math.round(b); while (b) [a, b] = [b, a % b]; return a || 1; }

export function find(doc, id) {
  const note = [...doc.querySelectorAll("part > measure > note")].find((n) => n.getAttribute("id") === id);
  if (!note) throw new EditError("that note is no longer in the score");
  const measure = note.parentNode, part = measure.parentNode;
  return { note, measure, part, partIdx: parts(doc).indexOf(part), measureIdx: kids(part, "measure").indexOf(measure) };
}

/** What holds at the start of measure ``mi`` of part ``part``: divisions, key, time, clefs. */
export function context(part, mi) {
  const c = { divisions: 1, fifths: 0, mode: null, beats: 4, beatType: 4, clefs: new Map(), staves: 1 };
  const ms = kids(part, "measure");
  for (let k = 0; k <= mi; k++) {
    for (const a of kids(ms[k], "attributes")) {
      const d = kid(a, "divisions"); if (d) c.divisions = parseFloat(d.textContent);
      const key = kid(a, "key"); if (key) { c.fifths = num(key, "fifths"); c.mode = kid(key, "mode")?.textContent || null; }
      const t = kid(a, "time"); if (t) { c.beats = parseInt(kid(t, "beats")?.textContent || "4", 10) || 4; c.beatType = parseInt(kid(t, "beat-type")?.textContent || "4", 10) || 4; }
      const s = kid(a, "staves"); if (s) c.staves = parseInt(s.textContent, 10) || 1;
      for (const cl of kids(a, "clef")) c.clefs.set(cl.getAttribute("number") || "1", cl.cloneNode(true));
    }
  }
  return c;
}
export function keyAlters(fifths) {
  const a = { C: 0, D: 0, E: 0, F: 0, G: 0, A: 0, B: 0 };
  for (let i = 0; i < Math.abs(fifths); i++) a[(fifths > 0 ? SHARPS : FLATS)[i]] = fifths > 0 ? 1 : -1;
  return a;
}

// ---- how long a bar is, and how long each voice in it is
const isGrace = (n) => !!kid(n, "grace");
const staffOf = (n) => kid(n, "staff")?.textContent || "1";
const voiceOf = (n) => kid(n, "voice")?.textContent || "1";
export const voiceKey = (n) => staffOf(n) + "|" + voiceOf(n);

export function barLength(part, mi) {  // quarters the time signature asks for
  const c = context(part, mi);
  return c.beats * 4 / c.beatType;
}
/** Quarters in each voice of the bar (chords and grace notes count once / not at all). */
export function voiceTotals(part, mi) {
  const m = kids(part, "measure")[mi], { divisions } = context(part, mi), out = new Map();
  for (const e of m.children) {
    if (e.tagName === "note") {
      if (isGrace(e) || kid(e, "chord")) continue;
      out.set(voiceKey(e), (out.get(voiceKey(e)) || 0) + num(e, "duration") / divisions);
    } else if (e.tagName === "forward") {
      const k = (kid(e, "staff")?.textContent || "1") + "|" + (kid(e, "voice")?.textContent || "1");
      out.set(k, (out.get(k) || 0) + num(e, "duration") / divisions);
    }
  }
  return out;
}
/** What a bar is supposed to hold: the time signature's length, except for a pickup or a last short bar (marked implicit), which keeps its own. */
export function wantedLength(part, mi, baseTotals) {
  const m = kids(part, "measure")[mi];
  if (m.getAttribute("implicit") === "yes" && baseTotals) return Math.max(0, ...baseTotals.values());
  return barLength(part, mi);
}
const QNAME = [[4, "a whole note"], [3, "a dotted half note"], [2, "a half note"], [1.5, "a dotted quarter"], [1, "a quarter note"], [0.75, "a dotted eighth"], [0.5, "an eighth note"], [0.25, "a sixteenth"]];
export function sayLength(q) {
  const hit = QNAME.find(([v]) => Math.abs(v - q) < 1e-6);
  if (hit) return hit[1];
  const whole = Math.floor(q + 1e-6);
  return `${+q.toFixed(2)} quarter notes`.replace(/^1 quarter notes$/, "a quarter note") + (whole ? "" : "");
}
/** {want, have, diff, text, ok} for the voice of the note ``id`` in its bar; ``diff`` > 0: the bar is short. */
export function fill(doc, id, base) {
  const { note, part, measureIdx } = find(doc, id), key = voiceKey(note);
  const have = voiceTotals(part, measureIdx).get(key) || 0;
  const bt = base ? voiceTotals(parts(base)[parts(doc).indexOf(part)], measureIdx) : null;
  const want = wantedLength(part, measureIdx, bt);
  const diff = +(want - have).toFixed(4);
  return { want, have, diff, ok: Math.abs(diff) < 1e-6,
    text: Math.abs(diff) < 1e-6 ? "The bar adds up." : diff > 0 ? `The bar is short by ${sayLength(diff)}.` : `The bar is over by ${sayLength(-diff)}.` };
}

// ---- notes of a bar, chord groups, names
export const notesOfBar = (part, mi) => kids(kids(part, "measure")[mi], "note").filter((n) => !isGrace(n));
/** The sounding events of a bar, chords as one: [{id, ids, rest, voice}] in document order. */
export function eventsOfBar(part, mi) {
  const out = [];
  for (const n of notesOfBar(part, mi)) {
    if (kid(n, "chord") && out.length) { out[out.length - 1].ids.push(n.getAttribute("id")); continue; }
    out.push({ id: n.getAttribute("id"), ids: [n.getAttribute("id")], rest: !!kid(n, "rest"), voice: voiceKey(n) });
  }
  return out;
}
function groupOf(note) {
  const g = [note];
  let e = note;
  if (kid(note, "chord")) { let p = note.previousElementSibling; while (p && !(p.tagName === "note" && !kid(p, "chord"))) p = p.previousElementSibling; if (p) { g.unshift(p); e = p; } }
  let nx = (g[g.length - 1]).nextElementSibling;
  while (nx && nx.tagName === "note" && kid(nx, "chord")) { g.push(nx); nx = nx.nextElementSibling; }
  return [...new Set(g)];
}
/** Keep the <backup> that follows an edited stretch of a voice pointing at the same place. */
function mendBackup(group, delta) {
  if (!delta) return;
  let e = group[group.length - 1].nextElementSibling;
  while (e && e.tagName !== "backup" && e.tagName !== "forward") e = e.nextElementSibling;
  if (e && e.tagName === "backup") { const d = kid(e, "duration"), v = parseFloat(d.textContent) + delta; if (v > 0) d.textContent = String(v); else e.remove(); }
}
const stripBeams = (m) => { for (const b of m.querySelectorAll("note > beam")) b.remove(); };

function setPitch(doc, note, letter, alter, octave, fifths) {
  const p = kid(note, "pitch"); if (!p) throw new EditError("a rest has no pitch");
  kid(p, "step").textContent = letter;
  let a = kid(p, "alter");
  if (alter !== 0 || a) { if (!a) { a = make(doc, "alter"); p.insertBefore(a, kid(p, "octave")); } a.textContent = String(alter); }
  kid(p, "octave").textContent = String(octave);
  note.querySelectorAll(":scope > accidental").forEach((x) => x.remove());
  const def = keyAlters(fifths)[letter];
  if (alter !== def) {
    const acc = make(doc, "accidental", ACC[String(alter)] || "natural");
    const after = [...note.children].filter((c) => c.tagName === "dot" || c.tagName === "type").pop() || kid(note, "duration");
    after.after(acc);
  }
}

/** Apply one op to the document.  Returns the id of the note to select next (or null).  Throws EditError when it cannot be done. */
export function apply(doc, op) {
  const { note, measure, part, measureIdx } = find(doc, op.id);
  const c = context(part, measureIdx);
  const pitch = kid(note, "pitch");
  switch (op.t) {
    case "step": {   // one step up or down the key
      if (!pitch) throw new EditError("A rest has no pitch.");
      let i = LETTERS.indexOf(kid(pitch, "step").textContent) + op.d, oct = num(pitch, "octave");
      if (i > 6) { i = 0; oct++; } else if (i < 0) { i = 6; oct--; }
      if (oct < 0 || oct > 8) throw new EditError("That is out of range.");
      setPitch(doc, note, LETTERS[i], keyAlters(c.fifths)[LETTERS[i]], oct, c.fifths);
      return op.id;
    }
    case "acc": {    // sharp / flat on or off, relative to the key
      if (!pitch) throw new EditError("A rest has no pitch.");
      const letter = kid(pitch, "step").textContent, def = keyAlters(c.fifths)[letter], cur = num(pitch, "alter"), want = def + op.a;
      setPitch(doc, note, letter, cur === want ? def : want, num(pitch, "octave"), c.fifths);
      return op.id;
    }
    case "len": {
      const L = LENGTHS.find((l) => l.q === op.q); if (!L) throw new EditError("That length is not in the list.");
      const g = groupOf(note), old = num(g[0], "duration"), D = c.divisions, nu = L.q * D;
      if (!Number.isInteger(nu)) throw new EditError("That length does not fit this score.");
      for (const n of g) {
        kid(n, "duration").textContent = String(nu);
        for (const x of kids(n, "type")) x.remove();
        for (const x of kids(n, "dot")) x.remove();
        for (const x of kids(n, "time-modification")) x.remove();
        for (const x of kids(n, "stem")) if (L.type === "whole") x.remove();
        const t = make(doc, "type", L.type);
        const ties = kids(n, "tie"), anchor = ties.length ? ties[ties.length - 1] : kid(n, "duration");
        (kid(n, "voice") || anchor).after(t);
        let last = t; for (let k = 0; k < L.dots; k++) { const d = make(doc, "dot"); last.after(d); last = d; }
        const r = kid(n, "rest"); if (r && r.getAttribute("measure")) r.removeAttribute("measure");
      }
      stripBeams(measure);
      mendBackup(g, (nu - old));
      return op.id;
    }
    case "rest": {   // a note becomes a rest of the same length
      const g = groupOf(note);
      if (!pitch) return op.id;
      for (const n of g.slice(1)) n.remove();
      const n = g[0];
      for (const tag2 of ["pitch", "accidental", "tie", "notations", "lyric", "stem", "beam", "notehead"]) for (const x of kids(n, tag2)) x.remove();
      for (const x of kids(n, "chord")) x.remove();
      n.insertBefore(make(doc, "rest"), kid(n, "duration"));
      stripBeams(measure);
      return op.id;
    }
    case "del": {    // the note goes; the bar gets shorter
      const g = groupOf(note), alone = g.length === 1;
      const events = eventsOfBar(part, measureIdx), at = events.findIndex((e) => e.ids.includes(op.id));
      const next = events[at + 1] || events[at - 1] || null;
      if (alone) { mendBackup(g, -num(note, "duration")); note.remove(); }
      else if (note === g[0]) { const nx = g[1]; for (const x of kids(nx, "chord")) x.remove(); note.remove(); }
      else note.remove();
      stripBeams(measure);
      return alone ? (next ? next.id : null) : (note === g[0] ? g[1].getAttribute("id") : g[0].getAttribute("id"));
    }
    case "addrest": {   // rests after the note (and its chord): lengths ``qs``, longest first; they are named nid, nid+1, ...
      const qs = op.qs || [op.q], D = c.divisions;
      let after = groupOf(note).slice(-1)[0], k = 0, added = 0;
      for (const q of qs) {
        const L = LENGTHS.find((l) => l.q === q); if (!L) throw new EditError("That length is not in the list.");
        const nu = L.q * D, r = make(doc, "note"); r.setAttribute("id", "spx" + (op.nid + k++));
        r.append(make(doc, "rest"), make(doc, "duration", nu));
        const vo = kid(note, "voice"); if (vo) r.append(make(doc, "voice", vo.textContent));
        r.append(make(doc, "type", L.type)); for (let d = 0; d < L.dots; d++) r.append(make(doc, "dot"));
        const st = kid(note, "staff"); if (st) r.append(make(doc, "staff", st.textContent));
        after.after(r); after = r; added += nu;
      }
      stripBeams(measure);
      mendBackup([after], added);
      return "spx" + op.nid;
    }
    default: throw new EditError("unknown fix " + op.t);
  }
}

/** The base with ops applied in order.  An op that no longer fits (the page was read again and the note is gone) is dropped and counted. */
export function build(baseXml, ops) {
  const doc = tag(parse(baseXml)), kept = [];
  let dropped = 0;
  for (const op of ops) { try { apply(doc, op); kept.push(op); } catch (e) { if (!(e instanceof EditError)) throw e; dropped++; } }
  return { doc, kept, dropped };
}

/** The list lengths that add up to ``q`` quarters, longest first (what a rest that fills a short bar is made of). */
export function decompose(q) {
  const out = [];
  for (const L of LENGTHS) while (q >= L.q - 1e-6 && out.length < 8) { out.push(L.q); q -= L.q; }
  return out;
}

/** The pitch of a note as text for messages: "F♯4". */
export function nameOf(note) {
  const p = kid(note, "pitch"); if (!p) return "rest";
  const a = num(p, "alter");
  return kid(p, "step").textContent + (a === 1 ? "♯" : a === -1 ? "♭" : a === 2 ? "𝄪" : a === -2 ? "𝄫" : "") + num(p, "octave");
}
export function lengthOf(note, divisions) { return num(note, "duration") / divisions; }

/** One bar of one part as a score of its own (clef, key and time first), for a close-up engraving.  Ids of the notes are kept. */
export function excerpt(doc, partIdx, mi) {
  const part = parts(doc)[partIdx], c = context(part, mi), name = doc.querySelectorAll("part-list > score-part")[partIdx]?.querySelector("part-name")?.textContent || "Part";
  const out = parse(`<score-partwise version="4.0"><part-list><score-part id="P1"><part-name print-object="no">${name.replace(/[<&]/g, "")}</part-name></score-part></part-list><part id="P1"/></score-partwise>`);
  const m = kids(part, "measure")[mi].cloneNode(true);
  for (const x of [...m.children]) if (x.tagName === "print" || x.tagName === "direction") x.remove();
  const a = out.createElement("attributes");
  a.append(make(out, "divisions", c.divisions));
  const key = make(out, "key"); key.append(make(out, "fifths", c.fifths)); if (c.mode) key.append(make(out, "mode", c.mode)); a.append(key);
  const time = make(out, "time"); time.append(make(out, "beats", c.beats), make(out, "beat-type", c.beatType)); a.append(time);
  if (c.staves > 1) a.append(make(out, "staves", c.staves));
  for (const [, cl] of [...c.clefs.entries()].sort()) a.append(out.importNode(cl, true));
  const imp = out.importNode(m, true);
  imp.insertBefore(a, imp.firstChild);
  imp.removeAttribute("width");
  out.querySelector("part").append(imp);
  return serialize(out);
}
