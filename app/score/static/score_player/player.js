// Score player: renders MusicXML with Verovio, plays it with a SoundFont synthesiser in the browser (spessasynth),
// follows playback with a cursor, and exports MP3 client-side.  Nothing here calls the server: tempo, part balance,
// solo/mute and loops change the running synthesiser; the server's only job is to produce the MusicXML.
//
// Licences: Verovio LGPL-3.0, spessasynth Apache-2.0, lamejs LGPL-3.0, FluidR3_GM soundfont MIT (see vendor/LICENSES.md).
import { readSmf, writeSmf } from "./smf.js";
import { choir, pitchPipe, metronome, speedRod, hairpin, noteValue, highlight } from "./stand.js";
import * as Edit from "./edit.js";
import { makeZip } from "./zip.js";
import { PitchTracker, comparePitch, detectPitch, midiName } from "./pitch.js";

const BASE = new URL(".", import.meta.url).href;
const SF_URL = BASE + "vendor/choir-piano.sf3";
const INST_SF_URL = BASE + "vendor/instruments.sf3";
const PROCESSOR_URL = BASE + "vendor/spessasynth_processor.min.js";
const VOICE_PROGRAM = 53, PIANO_PROGRAM = 0, VIOLA_PROGRAM = 41;
const CORE_PROGRAMS = new Set([PIANO_PROGRAM, VOICE_PROGRAM]);
const CLICK_PROGRAM = 0, CLICK_CH = 9, CLICK_HI = 76, CLICK_LO = 77;
const PIANO_NAME = /piano|klavier|keyboard|organ|orgel|accomp|pianoforte|clavier|cembalo|harp|harpsichord|celesta/i;
const GENERIC_STAFF_NAME = /^(treble|bass|alto|tenor)?\s*staff(\s*\d+)?$/i;
const VOICE_NAME = /\b(voice|soprano|alto|tenor|bass|sopran|alt|chor|choir|stimme|descant|baritone|mezzo|contralto|cantus|altus|bassus|vocals?|singer)\b/i;
const INSTRUMENT_PROGRAMS = [
  [/\b(contrabass|double\s+bass|string\s+bass|kontrabass|contrebasse)\b|\b(?:cb|db)\./i, 43],
  [/\b(violin|violine|violino|violon|vln|fiddle|geige)\b|\bvl\./i, 40],
  [/\b(viola|vla|bratsche)\b/i, 41],
  [/\b(cello|violoncello|violoncelle|vlc|vc)\b/i, 42],
  [/\b(trumpet|trompete|trompette|tromba|trp|tpt|cornet)\b/i, 56],
  [/\b(oboe|hautbois|cor\s+anglais|english\s+horn)\b|\bob\./i, 68],
  [/\b(clarinet|klarinette|clarinette|clarinetto|clar)\b|\bcl\./i, 71],
  [/\b(flute|flöte|flûte|flauto|piccolo)\b|\bfl\./i, 73],
];
function defaultProgramOf({ name = "", clef = "", hasLyrics = false, kind = "voice" }) {
  if (kind === "piano" || PIANO_NAME.test(name)) return PIANO_PROGRAM;
  for (const [rx, prog] of INSTRUMENT_PROGRAMS) if (rx.test(name)) return prog;
  if (hasLyrics || (!GENERIC_STAFF_NAME.test(name) && VOICE_NAME.test(name))) return VOICE_PROGRAM;
  if (clef === "C3") return VIOLA_PROGRAM;
  return PIANO_PROGRAM;
}
const DEFAULT_QBPM = 90;           // quarter-note BPM assumed when the score has no tempo marking (180 in x/2 meters)
const EXPORT_RATE = 44100;
const MAX_HASH_B64 = 40000;
// framed at screen height on a Space page (app.py APP_JS), the page scrolls in <body>; elsewhere the window scrolls
const scroller = () => (document.documentElement.classList.contains("ss-framed") ? document.body : window);
const MAX_HASH_XML_BYTES = 2_000_000;
const $ = (el, sel) => el.querySelector(sel);
const HEAR = [["equal", "Everyone"], ["loud", "Mine louder"], ["only", "Mine only"], ["without", "Without mine"]];
const svg = (body, fill = true) => `<svg viewBox="0 0 24 24" width="24" height="24" ${fill ? 'fill="currentColor"' : 'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'}>${body}</svg>`;
const ICON = {
  rewind: svg('<rect x="5" y="5" width="2.6" height="14" rx="1"/><path d="M19 6.2v11.6a1 1 0 0 1-1.55.83L9.6 13.3a1.6 1.6 0 0 1 0-2.6l7.85-5.33A1 1 0 0 1 19 6.2z"/>'),
  minus: svg('<path d="M6 12h12"/>', false),
  plus: svg('<path d="M12 6v12M6 12h12"/>', false),
  practice: svg('<path d="M5 3h14v18H5zM8 8h8M8 12h8M8 16h5M10 5V2h4v3"/>', false),
  close: svg('<path d="M6 6l12 12M18 6L6 18"/>', false),
  link: svg('<path d="M10 14a4 4 0 0 0 5.66 0l3-3a4 4 0 0 0-5.66-5.66l-1 1"/><path d="M14 10a4 4 0 0 0-5.66 0l-3 3a4 4 0 0 0 5.66 5.66l1-1"/>', false),
};

function sanitizeSvgNode(svgText) {
  const doc = new DOMParser().parseFromString(svgText, "image/svg+xml");
  const root = doc.documentElement;
  if (!root || root.localName !== "svg" || doc.querySelector("parsererror")) return null;
  for (const bad of root.querySelectorAll("script, foreignObject, iframe, object, embed")) bad.remove();
  for (const node of [root, ...root.querySelectorAll("*")]) {
    for (const attr of [...node.attributes]) {
      const n = attr.name.toLowerCase();
      if (n.startsWith("on") || ((n === "href" || n === "xlink:href") && !attr.value.trim().startsWith("#"))) {
        node.removeAttribute(attr.name);
      }
    }
  }
  return document.importNode(root, true);
}

function setSanitizedSvg(container, svgText) {
  const node = sanitizeSvgNode(svgText);
  container.replaceChildren(...(node ? [node] : []));
}

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v; else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids) e.append(c);
  return e;
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

let _scriptPromise = null;
function loadVerovio() {
  if (!_scriptPromise) {
    _scriptPromise = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = BASE + "vendor/verovio-toolkit-wasm.js";
      s.onload = async () => {
        // the wasm runtime initialises asynchronously; the toolkit constructor throws until it has
        for (let i = 0; i < 200; i++) {
          try { return resolve(new window.verovio.toolkit()); } catch (e) { await sleep(50); }
        }
        reject(new Error("Verovio did not initialise"));
      };
      s.onerror = () => reject(new Error("could not load " + s.src));
      document.head.append(s);
    });
  }
  return _scriptPromise;
}

async function loadWorklet(ctx) {
  try {
    await ctx.audioWorklet.addModule(PROCESSOR_URL);
  } catch (e) {
    const r = await fetch(PROCESSOR_URL);
    if (!r.ok) throw e;
    const url = URL.createObjectURL(new Blob([await r.text()], { type: "text/javascript" }));
    try { await ctx.audioWorklet.addModule(url); } finally { URL.revokeObjectURL(url); }
  }
}

// ------------------------------------------------------------------ audio engine
class Audio {
  constructor() { this.ready = null; this.ctx = null; this.synth = null; this.seq = null; this.sfBuffer = null; this.instBuffer = null; this.instReady = null; this.E = null; }
  init() {
    if (!this.ready) this.ready = this._init();
    return this.ready;
  }
  ensureInstruments() {
    if (!this.instReady) {
      this.instReady = (async () => {
        await this.init();
        const r = await fetch(INST_SF_URL);
        if (!r.ok) throw new Error(`instruments soundfont ${r.status}`);
        const buf = await r.arrayBuffer();
        this.instBuffer = buf;
        await this.synth.soundBankManager.addSoundBank(buf.slice(0), "instruments");
        return buf;
      })().catch((e) => { this.instReady = null; throw e; });
    }
    return this.instReady;
  }
  soundBankList() {
    const list = [{ bankOffset: 0, soundBankBuffer: this.sfBuffer.slice(0) }];
    if (this.instBuffer) list.push({ bankOffset: 0, soundBankBuffer: this.instBuffer.slice(0) });
    return list;
  }
  async _init() {
    const [E, sf] = await Promise.all([import(BASE + "vendor/audio-engine.js"), fetch(SF_URL).then((r) => {
      if (!r.ok) throw new Error(`soundfont ${r.status}`);
      return r.arrayBuffer();
    })]);
    this.E = E; this.sfBuffer = sf;
    const ctx = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: "interactive" });
    await loadWorklet(ctx);
    const synth = new E.WorkletSynthesizer(ctx);
    this.analyser = ctx.createAnalyser(); this.analyser.fftSize = 2048;
    synth.connect(this.analyser); this.analyser.connect(ctx.destination);
    await synth.soundBankManager.addSoundBank(sf.slice(0), "main");
    await synth.isReady;
    this.ctx = ctx; this.synth = synth;
    this.setClickChannel();
    this.seq = new E.Sequencer(synth, { skipToFirstNoteOn: false });
    return this;
  }
  setClickChannel() {
    const s = this.synth;
    if (!s) return;
    s.midiChannels?.[CLICK_CH]?.setDrums?.(true);
    s.programChange(CLICK_CH, CLICK_PROGRAM);
    s.controllerChange(CLICK_CH, 7, 110);
    s.controllerChange(CLICK_CH, 10, 64);
  }
  rms() {
    if (!this.analyser) return 0;
    const b = new Float32Array(this.analyser.fftSize); this.analyser.getFloatTimeDomainData(b);
    let s = 0; for (const v of b) s += v * v; return Math.sqrt(s / b.length);
  }
  async loadSong(smf) {
    const seq = this.seq;
    const done = new Promise((resolve, reject) => {
      const id = "sp-load-" + Math.random();
      const t = setTimeout(() => reject(new Error("the sequencer did not load the score")), 5000);
      seq.eventHandler.addEvent("songChange", id, () => { clearTimeout(t); seq.eventHandler.removeEvent("songChange", id); resolve(); });
    });
    seq.loadNewSongList([{ binary: smf, fileName: "score.mid" }]);
    await done;
    this.setClickChannel();
  }
}

// ------------------------------------------------------------------ the player
export class ScorePlayer {
  constructor(root, opts = {}) {
    this.root = root; this.opts = opts;
    this.audio = new Audio();
    this.audioFailed = null;
    this.tk = null; this.xml = null;
    this.parts = []; this.mix = {}; this.myPart = null;
    this.scale = 1; this.transpose = 0; this.soundMode = "voice"; this.countIn = true; this.metronome = false;
    this.loop = { on: false, a: 1, b: 1 };
    this.playing = false; this.posQ = 0; this.seqVersion = 0; this.selecting = null;
    this.entries = []; this.measures = []; this.idToEl = new Map(); this.lastIdx = -1; this.lastOn = [];
    this.baseXml = null; this.baseDoc = null; this.workDoc = null; this.ops = []; this.opSeq = 0;   // the server's score, and the fixes made on it (edit.js)
    this.sources = { bars: [], systems: {}, images: {}, parts: {}, pages: [] }; this.imgs = new Map();   // where each bar is on the uploaded page (barmap.py)
    this.checked = new Set(); this.sheet = null; this.tk2 = null; this._stopAtQ = null;
    this.pitchTracker = new PitchTracker((r) => this.feedPitchReading(r), () => this._onMicStopped());
    this.lastPitch = null; this.lastCue = null; this._cueNote = null; this.lastShareUrl = null; this.lastZip = null;
    this.queue = Promise.resolve();         // serialises score updates and loop changes (both reload the sequencer)
    this._build();
    this._restore();
    this._soundKeys();
    this._loadFromHash();
    addEventListener("hashchange", () => this._loadFromHash());
    addEventListener("pagehide", () => this.pitchTracker.stop());
    document.addEventListener("visibilitychange", () => { if (document.hidden) this.pitchTracker.stop(); });
    loadVerovio().then((tk) => { this.tk = tk; this.verovioReady = true; this._flushPending(); }).catch((e) => this.setStatus("error", "Score rendering failed: " + e.message));
    // load the synthesiser now (suspended until the first click) so that Play is immediate
    this.audio.init().then(() => this._flushPending()).catch((e) => {
      this.audioFailed = e.message;
      this.setStatus("error", "Audio could not start: " + e.message);
      this._flushPending();
    });
    addEventListener("resize", () => { clearTimeout(this._rz); this._rz = setTimeout(() => this._relayout(), 250); });
  }

  // ---------- UI
  _build() {
    const r = this.root; r.classList.add("sp"); r.innerHTML = "";
    const icon = (name) => { const s = el("span", { class: "sp-ico", "aria-hidden": "true" }); s.innerHTML = ICON[name]; return s; };
    const stat = (cls, cap, val) => el("span", { class: `sp-stat ${cls}` }, el("span", { class: "sp-cap" }, cap), val);
    this.statusEl = el("div", { class: "sp-status", role: "status", "aria-live": "polite" });
    // ---- toolbar
    this.voicesEl = el("div", { class: "sp-voices", role: "radiogroup", "aria-label": "My part" });
    this.fullBtn = el("button", { class: "sp-btn sp-chip sp-full", type: "button", "aria-pressed": "false", onclick: () => this.setView(this.view === "full" ? "part" : "full", true) }, "Full score");
    this.hearEl = el("div", { class: "sp-hear", role: "radiogroup", "aria-label": "Hear" },
      ...HEAR.map(([k, label]) => el("button", { class: "sp-btn sp-seg", type: "button", role: "radio", "aria-checked": String(k === "equal"), "data-preset": k, onclick: () => { this._hearChosen = true; this.preset(k); } }, label)));
    this.hearSel = el("select", { class: "sp-hear-sel", "aria-label": "Hear", onchange: () => { this._hearChosen = true; this.preset(this.hearSel.value); } }, ...HEAR.map(([k, label]) => el("option", { value: k }, label)));
    this.hearFace = el("span", { class: "sp-hear-face", "aria-hidden": "true" });
    this.hearBox = el("div", { class: "sp-hear-box" }, el("span", { class: "sp-tool-cap" }, "Hear"), this.hearEl, this.hearFace, this.hearSel);
    this.toolbar = el("div", { class: "sp-toolbar", hidden: true }, this.voicesEl, this.fullBtn);
    // ---- dock
    this.playBtn = el("button", { class: "sp-btn sp-play", type: "button", "aria-label": "Play", disabled: true, onclick: () => this.toggle() }, metronome());
    this.stopBtn = el("button", { class: "sp-btn sp-stop", type: "button", "aria-label": "Back to the start", title: "Back to the start", disabled: true, onclick: () => this.rewind() }, icon("rewind"));
    this.posVal = el("span", { class: "sp-val" }, "–");
    this.posEl = stat("sp-pos", "Bar", this.posVal);
    this.posEl.setAttribute("aria-live", "off");
    this.cueBtn = el("button", { class: "sp-btn sp-cue", type: "button", "aria-label": "Hear starting note", title: "Hear starting note", disabled: true, onclick: () => this.playCue() }, pitchPipe(null, true));
    this.tempo = el("input", { type: "range", min: 40, max: 160, step: 5, value: 100, "aria-label": "Speed in percent", oninput: () => this._setTempo(this.tempo.value / 100) });
    this.rod = el("div", { class: "sp-rod" }, this.tempo);
    this.tempoOut = el("output", { class: "sp-tempo-out" }, "");
    this.tempoPct = el("output", { class: "sp-val sp-tempo-pct", "aria-label": "Speed" }, "100%");
    this.tempoDown = el("button", { class: "sp-btn sp-tempo-step sp-tempo-down", type: "button", "aria-label": "Slower", onclick: () => this._stepTempo(-0.1) }, icon("minus"));
    this.tempoUp = el("button", { class: "sp-btn sp-tempo-step sp-tempo-up", type: "button", "aria-label": "Faster", onclick: () => this._stepTempo(0.1) }, icon("plus"));
    this.moreBtn = el("button", { class: "sp-btn sp-morebtn", type: "button", "aria-label": "Practice options and downloads", "aria-expanded": "false", onclick: () => this.toggleMore() }, icon("practice"));
    this.progFill = el("span", { class: "sp-prog-fill" });
    this.progLoop = el("span", { class: "sp-prog-loop", hidden: true });
    this.progEl = el("div", { class: "sp-prog", "aria-hidden": "true" }, this.progLoop, this.progFill);
    this.micBtn = el("button", { class: "sp-btn sp-mic", type: "button", "aria-label": "Check my pitch with the microphone", "aria-pressed": "false", disabled: true, onclick: () => this.toggleMic() }, "Check pitch");
    this.pitchText = el("span", { class: "sp-pitch-text" }, "Listening…");
    this.pitchEl = el("div", { class: "sp-pitch", hidden: true, role: "status", "aria-live": "off" }, this.pitchText,
      el("button", { class: "sp-btn sp-pitch-stop", type: "button", "aria-label": "Stop check", onclick: () => this.pitchTracker.stop() }, icon("close")));
    this.bar = el("div", { class: "sp-bar", hidden: true, role: "group", "aria-label": "Player controls" }, this.progEl, this.pitchEl,
      el("div", { class: "sp-bar-row" }, this.stopBtn, this.cueBtn, this.playBtn, this.posEl,
        el("div", { class: "sp-speed", role: "group", "aria-label": "Speed" }, this.tempoDown, stat("sp-speed-val", "Speed", this.tempoPct), this.tempoUp), this.moreBtn));
    // ---- practice panel
    this.countInEl = el("input", { type: "checkbox", checked: true, onchange: () => this._setCountIn(this.countInEl.checked) });
    this.metroEl = el("input", { type: "checkbox", checked: false, onchange: () => this._setMetronome(this.metroEl.checked) });
    this.trDown = el("button", { class: "sp-btn sp-tr-down", type: "button", "aria-label": "Transpose down", onclick: () => this.setTranspose(this.transpose - 1) }, icon("minus"));
    this.trUp = el("button", { class: "sp-btn sp-tr-up", type: "button", "aria-label": "Transpose up", onclick: () => this.setTranspose(this.transpose + 1) }, icon("plus"));
    this.trOut = el("output", { class: "sp-tr-out", "aria-label": "Transposition" }, "Original");
    this.soundSel = el("select", { class: "sp-sound", "aria-label": "Voice sound", onchange: () => this.setSoundMode(this.soundSel.value) },
      el("option", { value: "voice" }, "Choir"), el("option", { value: "my-piano", title: "My part on piano" }, "Mine on piano"), el("option", { value: "all-piano", title: "All parts on piano" }, "All on piano"));
    this.loopOn = el("input", { type: "checkbox", onchange: () => this._setLoop({ on: this.loopOn.checked }) });
    this.loopA = el("input", { type: "number", min: 1, value: 1, inputmode: "numeric", "aria-label": "Loop from bar", onchange: () => this._setLoop({ a: +this.loopA.value }, false) });
    this.loopB = el("input", { type: "number", min: 1, value: 1, inputmode: "numeric", "aria-label": "Loop to bar", onchange: () => this._setLoop({ b: +this.loopB.value }, false) });
    this.selectBtn = el("button", { class: "sp-btn sp-select", type: "button", disabled: true, title: "Tap the first and last bars on the score", onclick: () => this._startSelecting() }, "Mark bars");
    this.openEl = el("input", { type: "file", accept: ".musicxml,.xml,.mxl", class: "sp-open-input", "aria-label": "Open a MusicXML file", onchange: () => { const f = this.openEl.files[0]; if (f) this.openFile(f); this.openEl.value = ""; } });
    const sec = (title, ...kids) => el("div", { class: "sp-sec" }, el("h4", { class: "sp-sec-title" }, title), ...kids);
    this.soundKeys = el("div", { class: "sp-sound-keys", role: "radiogroup", "aria-label": "Voice sound" },
      ...Array.from(this.soundSel.options, o => el("button", { type: "button", class: "sp-btn sp-sound-key", "data-mode": o.value, title: o.title || o.text, "aria-label": o.title || o.text,
        role: "radio", "aria-checked": String(o.selected), onclick: () => this.setSoundMode(o.value) }, o.text)));
    this.soundKeys.addEventListener("keydown", e => {
      const dir = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (!dir) return;
      e.preventDefault();
      const keys = Array.from(this.soundKeys.children);
      const next = keys[(keys.indexOf(e.target) + dir + keys.length) % keys.length];
      next.focus(); next.click();
    });
    this.soundSel.tabIndex = -1;
    this.soundSel.setAttribute("aria-hidden", "true");
    this.pipe = el("div", { class: "sp-pipe" });
    const toggle = (input, text) => el("label", { class: "sp-check" }, input, el("span", {}, text));
    const loop = el("div", { class: "sp-loop" }, toggle(this.loopOn, "Loop"), this.loopA, "to", this.loopB, this.selectBtn);
    this.practiceEl = el("div", { class: "sp-practice" },
      loop,
      sec("Sound", this.soundKeys, this.soundSel),
      el("div", { class: "sp-key", role: "group", "aria-label": "Key" }, this.pipe, el("h4", {class: "sp-sec-title"}, "Key"), this.trOut, this.trDown, this.trUp, this.micBtn),
      sec("Speed", this.tempoOut, el("label", { class: "sp-tempo" }, this.rod),
        el("div", { class: "sp-clock" }, toggle(this.countInEl, "Count-in"), toggle(this.metroEl, "Metronome"))));
    this.partsEl = el("div", { class: "sp-parts" });
    this.mixEl = el("details", { class: "sp-panel sp-mix" }, el("summary", {}, "Balance"), this.partsEl);
    this.mixEl.open = matchMedia("(min-width: 1100px) and (min-height: 860px)").matches;
    this.dlMp3 = el("button", { class: "sp-btn sp-dl-mp3", type: "button", disabled: true, onclick: () => this.exportMp3() }, "MP3");
    this.dlZip = el("button", { class: "sp-btn sp-dl-zip", type: "button", disabled: true, hidden: true, "aria-label": "All parts (ZIP)", onclick: () => this.exportAllPartsZip() }, "All parts");
    this.dlMid = el("button", { class: "sp-btn sp-dl-mid", type: "button", disabled: true, onclick: () => this.exportMidi() }, "MIDI");
    this.dlXml = el("button", { class: "sp-btn sp-dl-xml", type: "button", disabled: true, onclick: () => this.exportXml() }, "MusicXML");
    this.shareBtn = el("button", { class: "sp-btn sp-share", type: "button", disabled: true, onclick: () => this.copyShareLink() }, icon("link"), el("span", {}, "Copy link"));
    this.prog = el("progress", { max: 1, value: 0, hidden: true });
    this.exportHint = el("p", { class: "sp-hint", "aria-live": "polite" });
    this.exportEl = el("div", { class: "sp-export", role: "group", "aria-label": "Downloads" }, this.prog, this.exportHint,
      el("div", { class: "sp-row sp-dl" }, this.dlMp3, this.dlMid, this.dlXml, this.dlZip));
    this.legendText = el("p", { class: "sp-legend" });
    this.checksBody = el("div", { class: "sp-checks-body" });
    this.checksEl = el("details", { class: "sp-panel sp-checks", hidden: true }, el("summary", {}, "Scan details"), this.legendText, this.checksBody);
    this.openRow = el("div", { class: "sp-open" }, el("button", { class: "sp-btn sp-linkbtn", type: "button", onclick: () => this.pickFile() }, "Open MusicXML"), this.openEl);
    this.moreClose = el("button", { class: "sp-btn sp-more-close", type: "button", "aria-label": "Close", onclick: () => this.toggleMore(false) }, icon("close"));
    this.moreEl = el("aside", { class: "sp-more", "aria-label": "Practice options and downloads" },
      el("div", { class: "sp-more-head" }, this.moreClose),
      el("div", { class: "sp-more-body" }, this.practiceEl, this.mixEl, this.checksEl,
        el("div", { class: "sp-extras" }, this.shareBtn, ...(this.opts.open === false ? [] : [this.openRow]))), this.exportEl);
    this.scrim = el("div", { class: "sp-scrim", hidden: true, onclick: () => this.toggleMore(false) });
    // ---- the score
    this.undoChip = el("button", { class: "sp-btn sp-undo-chip", type: "button", hidden: true, onclick: () => this.undo() }, "Undo");
    this.toastEl = el("div", { class: "sp-toast", role: "status", "aria-live": "polite", hidden: true });
    this.cursor = el("div", { class: "sp-cursor", hidden: true });
    this.scoreEl = el("div", { class: "sp-score", role: "group", "aria-label": "Score" });
    this.noteText = el("span", { class: "sp-note-text" });
    this.noteEl = el("div", { class: "sp-note", role: "status", hidden: true }, this.noteText);   // lives in the bar sheet
    this.wrap = el("div", { class: "sp-scorewrap" }, this.scoreEl, this.cursor);
    this._buildSheet();
    this.titleEl = el("span", { class: "sp-title" });
    this.imprint = el("div", { class: "sp-imprint" }, this.titleEl);
    this.viewport = el("div", {class: "sp-viewport"}, this.wrap);
    const line = el("div", {class: "sp-line"}, this.toastEl, this.statusEl);
    const col = el("div", { class: "sp-col" }, this.imprint, line, this.toolbar, this.undoChip, this.viewport);
    const placeHear = () => {
      if (this._panelIsSheet()) this.toolbar.after(this.hearBox);
      else this.practiceEl.before(this.hearBox);
    };
    placeHear();
    matchMedia("(min-width: 1100px)").addEventListener("change", () => { this.toggleMore(false); placeHear(); this._sizeBar(); });
    this.mainEl = el("div", { class: "sp-main" }, col, this.moreEl);
    r.append(this.mainEl, this.scrim, this.sheetEl, this.bar);
    const clearMessage = () => {
      this._toast("");
      this.statusEl.hidden = this.hasScore();
      if (this.prog.hidden && this.exportTimer) this._clearExport();
    };
    r.addEventListener("click", clearMessage, true);
    r.addEventListener("input", clearMessage, true);
    this.wrap.addEventListener("click", (e) => this._onScoreClick(e));
    this._wireLongPress();
    for (const ev of ["wheel", "touchmove", "keydown"]) addEventListener(ev, () => { this._userScrollAt = performance.now(); }, { passive: true });
    // any other scroll the player did not make itself (a dragged scrollbar, a jump to a link) counts as the singer's too
    document.addEventListener("scroll", (e) => {
      if (e.target !== document && e.target !== document.body && e.target !== this.viewport) return;
      if (performance.now() - (this._autoScrollAt || -1e9) > 1200) this._userScrollAt = performance.now();
    }, { passive: true, capture: true });
    if (window.ResizeObserver) new ResizeObserver(() => this._sizeBar()).observe(this.bar);
    this._updateTempoOut();
    this.setStatus("idle", 'Choose a photo or PDF');
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && this.sheet) { this.closeSheet(); return; }
      if (e.key === "Escape" && this.root.classList.contains("sp-more-open")) { this.toggleMore(false); return; }
      if (!this._active || !this.wrap.offsetParent) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && this.ops.length && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName || "")) { e.preventDefault(); this.undo(); return; }
      if (e.code === "Space" && !/INPUT|TEXTAREA|SELECT|BUTTON|SUMMARY/.test(document.activeElement?.tagName || "") && this.hasScore()) { e.preventDefault(); this.toggle(); }
    });
  }
  // the practice panel: a column beside the score on wide screens, a sheet over the score on narrow ones
  _pageScrolls() { return this._panelIsSheet() || scroller() === document.body; }
  _panelIsSheet() { return !matchMedia("(min-width: 1100px)").matches; }
  toggleMore(open = !this.root.classList.contains("sp-more-open")) {
    this.root.classList.toggle("sp-more-open", open);
    this.moreBtn.setAttribute("aria-expanded", String(open));
    this.scrim.hidden = !(open && this._panelIsSheet());
    if (open && this._panelIsSheet()) this.closeSheet();
  }
  pickFile() { this.openEl.click(); }
  _setChecks(c) {
    if (!c) return;
    const p = (t, cls) => el("p", { class: cls }, t);
    const body = [p(c.head, "sp-checks-head")];
    if (c.messages?.length) body.push(el("ul", {}, ...c.messages.map((m) => el("li", {}, m))));
    if (c.checks?.length) body.push(p("What was checked:", "sp-checks-sub"), el("ul", { class: "sp-checks-list" }, ...c.checks.map((m) => el("li", {}, m))));
    if (c.caveat) body.push(p(c.caveat, "sp-hint"));
    if (c.pending) body.push(p(c.pending, "sp-hint"));
    this.checksBody.replaceChildren(...body);
    this.checksEl.hidden = false; this.checksEl.dataset.level = c.level || "";
  }
  _state() { this.opts.onState?.({ active: !!this._active, has: this.hasScore() || !!this._active }); }
  _activate(on = true) { if (this._active !== on) { this._active = on; this._state(); if (on && this.hasScore()) this.shown(); } }
  // the start screen takes over (the page also cancels a scan that is still running): playback stops, late messages of that scan are dropped
  leave() {
    this.root.classList.remove("sp-reading");
    this.pause(); this.toggleMore(false); this.closeSheet();
    if (this.root.classList.contains("sp-busy")) {
      this._stoppedScan = this._scan; this.root.classList.remove("sp-busy");
      if (this.hasScore()) this.setStatus("info", "Scan stopped");
      else this.setStatus("idle", 'Choose a photo or PDF');
    }
    this._activate(false);
  }
  resume() { this._activate(true); }
  scanFailed(msg) {
    this.root.classList.remove("sp-reading");
    if (this._stoppedScan && this._stoppedScan === this._scan) return;    // stopped on purpose
    this.root.classList.remove("sp-busy");
    if (!this.hasScore()) { this._activate(false); this.setStatus("idle", 'Choose a photo or PDF'); }
    else this.setStatus("error", msg || "Scan incomplete.");
  }
  _toast(msg) {
    clearTimeout(this._toastT);
    this.toastEl.textContent = msg; this.toastEl.hidden = !msg;
    if (msg) this._toastT = setTimeout(() => { this.toastEl.hidden = true; }, 2500);
  }
  _sizeBar() { this.barH = this.bar.hidden ? 0 : Math.ceil(this.bar.getBoundingClientRect().height); this.root.style.setProperty("--sp-barh", this.barH + "px");
    for (const e of [document.documentElement, document.body]) e.style.scrollPaddingBottom = this.barH ? this.barH + 8 + "px" : "";
    document.body.style.paddingBottom = this.barH && this._pageScrolls() ? this.barH + 12 + "px" : "";
  }
  setMyPart(name) {
    if (!this.mix[name]) return;
    this.myPart = name; this._save(); this._markVoices();
    if (!this._hearChosen && (this.root.dataset.preset || "equal") === "equal") this.preset("loud");
    if (this.xml && this.tk) { if (this.view === "part") { this._renderScore(); this._moveCursor(true); } else this._spotlight(); }
    this._drawDoubts(); if (this.sheet) this._renderSheet();
    if (this.root.dataset.preset && this.root.dataset.preset !== "equal") this.preset(this.root.dataset.preset);   // follow the new choice
    if (this.soundMode === "my-piano" && this.xml && this.audio.synth) this._enqueue(() => this._reloadForLoop(), "Could not update part sound: ");
  }
  _stepTempo(d) { const v = clamp(Math.round((this.scale + d) * 20) / 20, 0.4, 1.6); this.tempo.value = Math.round(v * 100); this._setTempo(v); }
  setTranspose(st) {
    this.transpose = clamp(Math.round(st), -6, 6);
    this._pitchPipe();
    this.trOut.textContent = this.transpose === 0 ? "Original" : `${this.transpose > 0 ? "+" : ""}${this.transpose} st`;
    this.root.dataset.transpose = String(this.transpose);
    if (this.xml && this.audio.synth) return this._enqueue(() => this._reloadForLoop(), "Could not change key: ");
    return Promise.resolve();
  }
  setSoundMode(mode) {
    this.soundMode = ["voice", "my-piano", "all-piano"].includes(mode) ? mode : "voice";
    this.soundSel.value = this.soundMode;
    this._soundKeys();
    this._save();
    if (this.xml && this.audio.synth) return this._enqueue(() => this._reloadForLoop(), "Could not change sound: ");
    return Promise.resolve();
  }
  _setCountIn(on) {
    this.countIn = !!on;
    this.countInEl.checked = this.countIn;
    this._save();
    if (this.xml && this.audio.synth) return this._enqueue(() => this._reloadForLoop(), "Could not change count-in: ");
    return Promise.resolve();
  }
  _setMetronome(on) {
    this.metronome = !!on;
    this.metroEl.checked = this.metronome;
    this._save();
    if (this.xml && this.audio.synth) return this._enqueue(() => this._reloadForLoop(), "Could not change metronome: ");
    return Promise.resolve();
  }
  _clearExport() {
    clearTimeout(this.exportTimer);
    this.exportTimer = null;
    this.exportHint.textContent = "";
  }
  _exportStatus(kind, msg) {
    clearTimeout(this.exportTimer);
    this.exportHint.textContent = msg;
    if (kind !== "info") this.exportTimer = setTimeout(() => this._clearExport(), 2500);
    if (this._panelIsSheet() && !this.root.classList.contains("sp-more-open")) this.setStatus(kind, msg);
  }
  setStatus(kind, msg) {
    clearTimeout(this.statusTimer);
    this.statusEl.dataset.kind = kind;
    this.statusEl.textContent = msg;
    this.statusEl.hidden = false;
    if (kind === "ok" || kind === "info") this.statusTimer = setTimeout(() => { this.statusEl.hidden = true; }, 2500);
  }
  hasScore() { return this.parts.length > 0; }

  _save() { try { localStorage.setItem("scorescan.player", JSON.stringify({ myPart: this.myPart, countIn: this.countIn, metronome: this.metronome, soundMode: this.soundMode, view: this.viewChoice || undefined })); } catch (e) { /* private mode: fine */ } }
  _restore() {
    try {
      const s = JSON.parse(localStorage.getItem("scorescan.player") || "{}");
      if (typeof s.countIn === "boolean") { this.countIn = s.countIn; this.countInEl.checked = s.countIn; }
      if (typeof s.metronome === "boolean") { this.metronome = s.metronome; this.metroEl.checked = s.metronome; }
      if (["voice", "my-piano", "all-piano"].includes(s.soundMode)) { this.soundMode = s.soundMode; this.soundSel.value = s.soundMode; }
      this.myPart = s.myPart || null;
      if (s.view === "part" || s.view === "full") this.viewChoice = s.view;
    } catch (e) { /* ignore */ }
  }

  // ---------- messages from the server (JSON string or object): {kind: status|partial|page|final, xml?, note}
  handleMessage(m) {
    const d = typeof m === "string" ? JSON.parse(m) : m;
    if (d.kind === "checks" && d.scan && d.scan !== this._scan) return Promise.resolve();   // a late note about an earlier scan
    if (d.scan && d.scan === this._stoppedScan) return Promise.resolve();                    // a scan stopped by leaving it
    (this.events ||= []).push({ kind: d.kind, t: performance.now(), seq: d.seq });
    this.root.dataset.stage = d.kind;
    if (d.scan && d.scan !== this._scan) { this._scan = d.scan; this._newScan(); this._activate(true); this._scrollToMe(); }   // a new scan: the player takes the screen
    if (d.doubts) this.doubts = d.doubts;
    if (d.sources) this._mergeSources(d.sources);
    if (d.checks) this._setChecks(d.checks);
    if (d.kind === "checks") return Promise.resolve();
    if (!d.xml) { this.root.classList.add("sp-busy"); this.setStatus("scan", d.note || ""); return Promise.resolve(); }
    this.setStatus("scan", d.note || "");
    return this.update(d.xml);
  }
  _scrollToMe() { scroller().scrollTo({ top: 0 }); }
  _scrollTo(e, margin, onlyIfFar = false) {
    const r = e.getBoundingClientRect();
    if (onlyIfFar && r.top >= 0 && r.top < innerHeight * 0.6) return;
    if (!this._pageScrolls() && e === this.wrap) { this.viewport.scrollTop = 0; return; }
    const s = scroller(); s.scrollTo({ top: (s === window ? scrollY : s.scrollTop) + r.top - margin, behavior: "smooth" });
  }
  // a MusicXML (.musicxml/.xml) or compressed (.mxl) file chosen in the browser: it never leaves the machine
  async openFile(file) {
    this.root.dataset.title = file.name.replace(/\.[^.]+$/, "");
    const buf = await file.arrayBuffer(), zip = new Uint8Array(buf, 0, 2);
    const isZip = zip[0] === 0x50 && zip[1] === 0x4b;
    return this.update(isZip ? buf : new TextDecoder().decode(buf), "MusicXML opened");
  }

  // ---------- loading a score (called for every streamed update)
  update(xml, note) {
    this.root.classList.remove("sp-reading");
    let render = xml;
    if (typeof xml === "string") {   // the server's score becomes the base; the fixes made so far are put on it again
      try {
        const r = this._derive(xml); render = r.render;
        if (r.dropped) note = `${r.dropped} incompatible ${r.dropped === 1 ? "fix" : "fixes"} dropped`;
      } catch (e) { console.error(e); this.workDoc = null; this.baseXml = null; this.baseDoc = null; this.ops = []; }   // not editable; shown as it is
    } else { this.workDoc = null; this.baseXml = null; this.baseDoc = null; this.ops = []; }
    this.pending = { xml: render, note };
    this._activate(true);
    return this._enqueue(() => this._apply(), "Could not show the score: ");
  }
  _enqueue(fn, errPrefix) {
    this.queue = this.queue.then(fn).catch((e) => { console.error(e); this.setStatus("error", errPrefix + e.message); });
    return this.queue;
  }
  _flushPending() { if (this.pending && this.tk && (this.audio.synth || this.audioFailed)) this._enqueue(() => this._apply(), "Could not show the score: "); }
  async _apply() {
    const p = this.pending; if (!p) return;
    if (p.xml === this.xml) { this.pending = null; if (p.note) this.setStatus("ok", p.note); this.root.classList.remove("sp-busy"); this._drawDoubts(); return; }
    if (!this.tk || (!this.audio.synth && !this.audioFailed)) return;     // flushed when Verovio and audio settle
    this.pending = null;
    const wasPlaying = this.playing, q = this.posQ;
    if (wasPlaying) this._pauseNow();
    this._loadScore(p.xml);
    this.xml = p.xml;
    this.root.classList.add("sp-hasscore");        // (the score box is not displayed before: it has no size to draw in)
    this.toolbar.hidden = false;
    this.titleEl.textContent = this.workDoc?.querySelector("work-title, movement-title")?.textContent || this.root.dataset.title || "";
    this._pitchPipe();
    this._buildParts();                            // (before drawing: the part view shows my part)
    this._soundKeys();
    this._renderScore();
    this._drawDoubts();
    this._clampLoop();
    if (this.sheet) this._renderSheet();
    if (this.audio.synth) await this._loadSequence();
    this.posQ = Math.min(q, this.totalQ);
    this._updatePos();
    for (const b of [this.dlMid, this.dlXml, this.selectBtn, this.shareBtn, this.micBtn]) b.disabled = false;
    const voices = this.parts.filter((x) => x.kind === "voice");
    this.dlZip.hidden = voices.length < 2;
    for (const b of [this.playBtn, this.stopBtn, this.cueBtn, this.dlMp3, this.dlZip]) b.disabled = !this.audio.synth;
    this.bar.hidden = false;
    this._updateTempoOut(); this._sizeBar(); this._state();
    if (this.root.dataset.stage !== "partial" && this.root.dataset.stage !== "page") this._syncUrl();
    this.root.classList.remove("sp-busy");
    if (this.audioFailed) this.setStatus("error", `Audio unavailable (${this.audioFailed}). Score view and MusicXML/MIDI downloads are ready.`);
    else if (p.note) this.setStatus("ok", p.note);
    if (wasPlaying && this.audio.synth) await this._play();
  }

  _loadScore(xml) {
    const tk = this.tk;
    tk.setOptions({ inputFrom: typeof xml === "string" ? "musicxml" : "auto", pageWidth: 1000, pageHeight: 60000, scale: 40, adjustPageHeight: true, breaks: "auto", footer: "none", header: "none", svgViewBox: true, font: "Leipzig", midiTempoAdjustment: 1 });
    const ok = typeof xml === "string" ? tk.loadData(xml) : tk.loadZipDataBuffer(xml);
    if (!ok) throw new Error("Verovio could not read the MusicXML: " + (tk.getLog() || "").slice(-300));
    const mei = tk.getMEI({});
    const smf = readSmf(Uint8Array.from(atob(tk.renderToMIDI()), (c) => c.charCodeAt(0)).buffer);
    const tm = tk.renderToTimemap({ includeMeasures: true, includeRests: false });
    this.mei = mei; this.smf = smf;
    // structure: parts and the MIDI tracks (one per staff) that belong to them
    const doc = new DOMParser().parseFromString(mei, "application/xml");
    const top = doc.querySelector("scoreDef > staffGrp");
    const parts = [];
    const label = (e) => (e.querySelector(":scope > label")?.textContent || e.querySelector(":scope > labelAbbr")?.textContent || "").trim();
    const clefOf = (e) => {
      const sd = e.tagName === "staffDef" ? e : e.querySelector("staffDef");
      const cl = sd?.querySelector("clef");
      const shape = cl?.getAttribute("shape") || sd?.getAttribute("clef.shape") || "";
      const line = cl?.getAttribute("line") || sd?.getAttribute("clef.line") || "";
      return shape && line ? `${shape}${line}` : shape;
    };
    const staffNumsOf = (e) => (e.tagName === "staffDef" ? [e] : [...e.querySelectorAll("staffDef")])
      .map((s) => s.getAttribute("n")).filter(Boolean);
    for (const c of top ? top.children : []) {
      if (c.tagName === "staffDef") parts.push({ name: label(c), staves: 1, clef: clefOf(c), staffNums: staffNumsOf(c) });
      else if (c.tagName === "staffGrp") parts.push({ name: label(c) || label(c.querySelector("staffDef") || c), staves: c.querySelectorAll("staffDef").length, clef: clefOf(c), staffNums: staffNumsOf(c) });
    }
    const tracks = smf.tracks.filter((t) => t.notes.length);
    const nStaves = parts.reduce((n, p) => n + p.staves, 0);
    if (nStaves !== tracks.length) throw new Error(`cannot match ${nStaves} staves to ${tracks.length} MIDI tracks (a staff has no notes?)`);
    let k = 0;
    parts.forEach((p, i) => {
      p.tracks = tracks.slice(k, k + p.staves); k += p.staves;
      p.name = p.name || (parts.length === 1 ? "Part" : `Part ${i + 1}`);
      p.hasLyrics = p.staffNums.some((n) => doc.querySelector(`staff[n="${n}"] syl`) !== null);
      const isVoiceName = !GENERIC_STAFF_NAME.test(p.name) && VOICE_NAME.test(p.name) && !INSTRUMENT_PROGRAMS.some(([rx]) => rx.test(p.name));
      p.kind = (p.staves >= 2 && !isVoiceName && !p.hasLyrics) || PIANO_NAME.test(p.name) ? "piano" : "voice";
      p.defaultProgram = defaultProgramOf(p);
      p.notes = p.tracks.flatMap((t) => t.notes);
    });
    if (parts.length > 14) throw new Error(`${parts.length} parts: at most 14 can be played`);
    this.newParts = parts;
    // tempo: the score's own marks when it has any, else the assumed one (as the server's tracks did)
    const explicit = (typeof xml === "string" && /<sound[^>]*\btempo=|<metronome\b/.test(xml)) || /<tempo[ >]/.test(mei);
    const m = mei.match(/<meterSig\b[^>]*\bcount="(\d+)"[^>]*\bunit="(\d+)"/);
    const count = m ? +m[1] : 4, unit = m ? +m[2] : 4;
    this.meter = { count, unit };
    this.assumed = !explicit;
    const qbpm = unit === 2 ? DEFAULT_QBPM * 2 : DEFAULT_QBPM;
    this.tempoMap = explicit && smf.tempos.length ? smf.tempos.map((t) => ({ tick: t.tick, bpm: 60e6 / t.usPerQ })) : [{ tick: 0, bpm: qbpm }];
    if (this.tempoMap[0].tick !== 0) this.tempoMap.unshift({ tick: 0, bpm: this.tempoMap[0].bpm });
    this.ppq = smf.ppq;
    for (const m of this.tempoMap) m.secPerTick = Math.round(60e6 / m.bpm) / (1e6 * this.ppq);
    this.entries = tm.filter((e) => e.on || e.off || e.measureOn).map((e) => ({ q: e.qstamp, on: e.on || [], off: e.off || [], measure: e.measureOn }));
    this.measures = [];
    for (const e of this.entries) if (e.measure) this.measures.push({ id: e.measure, q: e.q, n: this.measures.length + 1 });
    const endQ = Math.max(0, ...parts.flatMap((p) => p.notes.map((n) => n.t1 / this.ppq)));
    this.totalQ = Math.max(endQ, this.entries.length ? this.entries[this.entries.length - 1].q : 0);
    this.measures.forEach((m2, i) => { m2.qEnd = i + 1 < this.measures.length ? this.measures[i + 1].q : this.totalQ; });
  }

  // Verovio options for the width the score is drawn at.  pageWidth = width / (scale/100) draws the page at exactly the
  // wrap's width, and the distance between two staff lines comes out at about 0.157 x scale px, so `scale` is the note size.
  // view "part" (one staff, the phone's default): about 9.6 px on a phone, spaced tightly enough that a line holds 2-3 bars of a
  // hymn in 4/2 and a screen most of the piece.  view "full" on a phone: about 8 px, an overview of all staves (tests/ui/test_engraving.py).
  // The lyric size and spacing follow so that syllables do not run into each other.
  static engraveOptions(width, view = "part") {
    const w = Math.round(width);
    const base = { footer: "none", header: "none", svgViewBox: true, font: "Leipzig", breaks: "auto", adjustPageHeight: true, pageHeight: 60000, midiTempoAdjustment: 1,
      svgAdditionalAttribute: ["staff@n", "syl@con", "slur@startid", "tie@startid", "fermata@staff", "dir@staff", "dynam@staff", "hairpin@staff", "tempo@staff"] };
    const tier = w < 520 ? "phone" : w < 760 ? "tablet" : "desktop";
    const t = {
      phone:   { scale: 56, lyricSize: 3.6, spacingNonLinear: 0.55, spacingLinear: 0.2, measureMinWidth: 15, lyricWordSpace: 1.6, lyricTopMinMargin: 2.0, lyricHeightFactor: 1.3,
        pageMarginLeft: 20, pageMarginRight: 20, pageMarginTop: 20, pageMarginBottom: 20, spacingSystem: 3, spacingStaff: 4 },
      tablet:  { scale: 52, lyricSize: 3.6, spacingNonLinear: 0.6, spacingLinear: 0.22, measureMinWidth: 18, lyricWordSpace: 1.4, lyricTopMinMargin: 3.0, lyricHeightFactor: 1.3,
        pageMarginLeft: 30, pageMarginRight: 30, pageMarginTop: 30, pageMarginBottom: 30, spacingSystem: 8 },
      desktop: { scale: 48, lyricSize: 3.5, spacingNonLinear: 0.56, spacingLinear: 0.22, measureMinWidth: 15, lyricWordSpace: 1.2, lyricTopMinMargin: 3.0, lyricHeightFactor: 1.3,
        pageMarginLeft: 40, pageMarginRight: 40, pageMarginTop: 30, pageMarginBottom: 30, spacingSystem: 10 },
    }[tier];
    if (view === "full" && tier === "phone") Object.assign(t, { scale: 44, spacingSystem: 2, lyricSize: 3.8 });
    return { tier, options: { ...base, ...t, pageWidth: Math.round(w / (t.scale / 100)) } };
  }

  // what is drawn: "part" (my part alone) or "full" (every part, mine in front).  A choice made by tapping is kept; otherwise
  // a phone starts with my part and a wider screen with the full score.  A score with one part, or one that is not
  // MusicXML text (an .mxl opened from a file), is always drawn in full.
  _resolveView() {
    if (this.parts.length < 2 || typeof this.xml !== "string") return "full";
    return this.viewChoice || (this._narrow() ? "part" : "full");
  }
  _narrow() { return (this.wrap.clientWidth || this.root.clientWidth || innerWidth) < 520; }
  setView(v, explicit = false) {
    if (explicit) { this.viewChoice = v; this._save(); }
    if (this.xml && this.tk) { this._renderScore(); this._moveCursor(true); }
    else this._markVoices();
  }
  // the MusicXML that is drawn: my part alone, or every part with short names on a phone; null = draw the score as loaded
  _viewXml(view) {
    if (typeof this.xml !== "string" || (view === "full" && !this._narrow())) return null;
    const doc = new DOMParser().parseFromString(this.xml, "application/xml");
    if (doc.querySelector("parsererror")) return null;
    const sps = [...doc.querySelectorAll("part-list > score-part")], ps = [...doc.querySelectorAll("score-partwise > part")];
    if (sps.length !== this.parts.length || ps.length !== this.parts.length) return null;
    if (view === "part") {
      const keep = this._myPartIdx();
      sps.forEach((x, i) => { if (i !== keep) x.remove(); });
      ps.forEach((x, i) => { if (i !== keep) x.remove(); });
      doc.querySelectorAll("part-list > part-group").forEach((g) => g.remove());
      for (const tag of ["part-name", "part-abbreviation"]) sps[keep].querySelector(tag)?.setAttribute("print-object", "no");
    } else {
      sps.forEach((x, i) => {
        const name = this.parts[i].name, ab = x.querySelector("part-abbreviation")?.textContent.trim();
        const short = ab || (/^(soprano|alto|tenor|bass)/i.test(name) ? name[0].toUpperCase() + (name.match(/\d+$/)?.[0] || "") : name.length > 6 ? name.slice(0, 4) + "." : name);
        const pn = x.querySelector("part-name"); if (pn) pn.textContent = short;
      });
    }
    return new XMLSerializer().serializeToString(doc);
  }

  _renderScore() {
    const w = Math.max(280, this.wrap.clientWidth || this.root.clientWidth || 900);
    const pad = parseFloat(getComputedStyle(this.wrap).paddingLeft) * 2 || 0;
    this._autoScrollAt = performance.now();                    // the page height changes: that scroll is not the singer's
    if (!this._draw(this._resolveView(), w, pad, true)) this._draw("full", w, pad, false);   // else: the score as loaded
    this.root.dataset.view = this.view;
    this._markVoices();
    this._spotlight();
    this.engrave.lyrics = this._nudgeLyrics();
    this._drawLoop();
    this._drawDoubts();
  }
  // one drawing of the score: `transformed` draws _viewXml(view) with its own toolkit, whose bars must match the played score's
  // one for one (their ids differ, so they are matched by order); false = not drawn that way
  _draw(view, w, pad, transformed) {
    const eng = ScorePlayer.engraveOptions(w - pad, view), options = { ...eng.options, ...(window.__spEngraveOverride || {}) };
    let tk = this.tk, entries = this.entries;
    const vx = transformed ? this._viewXml(view) : null;
    if (vx) {
      const tv = this.tkView ||= new window.verovio.toolkit();
      tv.setOptions({ ...options, inputFrom: "musicxml" });
      if (vx === this._viewLoaded) tv.redoLayout();
      else if (tv.loadData(vx)) this._viewLoaded = vx;
      else { this._viewLoaded = null; return false; }
      tk = tv;
      // its times, moved onto the played score's: a part alone keeps its own bar lengths, the full score stretches a bar to its
      // longest part (read scores often have bars that do not add up), so a time is the played bar's start plus the time into the bar
      const starts = tv.renderToTimemap({ includeMeasures: true, includeRests: true }).filter((e) => e.measureOn).map((e) => e.qstamp);
      if (starts.length !== this.measures.length) return false;
      const toPlayed = (q) => { let k = 0; while (k + 1 < starts.length && starts[k + 1] <= q + 1e-6) k++; return this.measures[k].q + (q - starts[k]); };
      entries = tv.renderToTimemap({ includeMeasures: true, includeRests: false }).filter((e) => e.on || e.off)
        .map((e) => ({ q: toPlayed(e.qstamp), on: e.on || [], off: e.off || [] }))
        .concat(this.measures.map((m) => ({ q: m.q, on: [], off: [] })))           // every bar starts an entry: the line moves on while my part rests
        .sort((a, b) => a.q - b.q || b.off.length - a.off.length);
    } else if (view === "part") return false;                // my part alone needs the MusicXML text
    else { tk.setOptions(options); tk.redoLayout(); }
    const n = tk.getPageCount();
    this.scoreEl.innerHTML = "";
    for (let i = 1; i <= n; i++) this.scoreEl.append(el("div", { class: "sp-page" }));
    [...this.scoreEl.children].forEach((d, i) => { setSanitizedSvg(d, tk.renderToSVG(i + 1)); });
    const els = new Map();
    if (tk !== this.tk) {
      const drawn = [...this.scoreEl.querySelectorAll("g.measure")];
      if (drawn.length !== this.measures.length) return false;
      this.measures.forEach((m, i) => els.set(m.id, drawn[i]));
    } else for (const m of this.measures) { const e = document.getElementById(m.id); if (e) els.set(m.id, e); }
    this.measureEls = els; this.viewEntries = entries; this.view = view;
    this.engrave = { width: w, tier: eng.tier, view, options };
    this.idToEl = new Map(); this.lastIdx = -1; this.lastOn = [];
    return true;
  }
  _staffParts() {
    return this.parts.flatMap((part, i) => Array(part.staves).fill(i));
  }
  _myStaves() {
    return new Set(this._staffParts().flatMap((pi, i) => pi === this._myPartIdx() ? [String(i + 1)] : []));
  }
  _mixInk() {
    if (this.view !== "full") return;
    this.parts.forEach((p, i) => {
      const ink = this.gainOf(p) ? Math.min(1, .12 + p.vol * .88 / 75) : .12;
      this.scoreEl.style.setProperty("--ink-" + i, String(ink));
    });
  }
  _spotlight() {
    const full = this.view === "full" && this.parts.length > 1;
    const parts = this._staffParts(), selected = this._myPartIdx();
    const mark = (g, numbers) => {
      const ids = full ? numbers.map(n => parts[Number(n) - 1]).filter(Number.isInteger) : [];
      g.classList.toggle("sp-other", ids.length > 0 && !ids.includes(selected));
      if (ids.length && !g.parentElement.closest("g.staff")) {
        const ink = ids.map(i => "var(--ink-" + i + ", 1)");
        g.style.opacity = ink.length === 1 ? ink[0] : "max(" + ink.join(",") + ")";
      }
    };
    this._mixInk();
    for (const g of this.scoreEl.querySelectorAll("g.staff[data-n]")) mark(g, [g.dataset.n]);
    for (const g of this.scoreEl.querySelectorAll("g[data-staff]")) mark(g, g.dataset.staff.split(/\s+/));
    for (const g of this.scoreEl.querySelectorAll("g[data-startid]")) {
      const id = g.dataset.startid.replace(/^#/, ""), st = id && this.scoreEl.querySelector("#" + CSS.escape(id))?.closest("g.staff");
      if (st) mark(g, [st.dataset.n]);
    }
    if (full) for (const line of this.scoreEl.querySelectorAll("g.barLine")) {
      const staves = line.closest("g.measure")?.querySelectorAll("g.staff");
      const strokes = line.querySelectorAll(":scope > path");
      if (staves?.length === strokes.length) strokes.forEach((stroke, i) => mark(stroke, [staves[i].dataset.n]));
    }
    highlight(this.scoreEl);
  }
  _soundKeys() {
    const label = !this.parts.length || this.parts.some((p) => p.defaultProgram === VOICE_PROGRAM) ? "Choir" : "Parts";
    const opt = this.soundSel.querySelector('option[value="voice"]');
    if (opt) opt.textContent = label;
    for (const key of this.soundKeys.children) {
      if (key.dataset.mode === "voice") { key.textContent = label; key.title = label; key.setAttribute("aria-label", label); }
      const on = key.dataset.mode === this.soundMode;
      key.setAttribute("aria-checked", String(on));
      key.tabIndex = on ? 0 : -1;
    }
  }
  _pitchPipe() {
    const key = this.workDoc?.querySelector("key");
    const fifths = key?.querySelector("fifths")?.textContent;
    const relative = key?.querySelector("mode")?.textContent === "minor" ? 9 : 0;
    const tonic = fifths != null ? ((+fifths * 7 + relative + this.transpose) % 12 + 12) % 12 : null;
    this.pipe.replaceChildren(pitchPipe(tonic));
    this.cueBtn.replaceChildren(pitchPipe(tonic, true));
  }
  _hearPictures() {
    const section = Math.floor(this._myPartIdx() * 4 / this.parts.length);
    for (const [i, button] of Array.from(this.hearEl.children).entries()) {
      button.replaceChildren(choir(button.dataset.preset, section), el("span", {}, HEAR[i][1]));
    }
    this.hearFace.replaceChildren(choir(this.hearSel.value, section), el("span", {}, this.hearSel.selectedOptions[0].text));
  }
  _markVoices() {
    this._hearPictures();
    for (const b of this.voicesEl.children) b.setAttribute("aria-checked", String(b.dataset.part === this.myPart));
    const can = this.parts.length > 1 && typeof this.xml === "string";
    this.fullBtn.hidden = !can;
    this.fullBtn.setAttribute("aria-pressed", String(this.view === "full"));
    this.root.classList.toggle("sp-solo-part", this.parts.length < 2);
  }

  // Verovio spaces the notes, not the words: a syllable wider than the distance to the next note runs into it (measured:
  // 'night' / 're' on a phone).  Options cannot cure that (spacing options barely move it), so after the layout each lyric
  // row is spread out just enough that no two syllables touch, and kept inside its system.  Hyphens follow their syllables.
  // Returns what was moved: {rows, moved, maxShiftPx, stuck} (stuck: rows that are too crowded to fit even so).
  _nudgeLyrics(root = this.scoreEl) {
    const stat = { rows: 0, moved: 0, maxShiftPx: 0, stuck: 0 };
    const perStaff = new Map();   // system id -> its syllables
    for (const g of root.querySelectorAll("g.syl")) {
      const t = g.querySelector(":scope > text"); if (!t) continue;
      const staff = g.closest("g.staff"), sys = g.closest("g.system"); if (!staff || !sys) continue;
      const b = t.getBBox(), rects = [...g.querySelectorAll(":scope > rect")];
      if (!perStaff.has(sys.id)) perStaff.set(sys.id, { sys, items: [] });   // (a g.staff is one staff of one *measure*)
      perStaff.get(sys.id).items.push({ t, rects, hyphen: g.dataset.con === "d", y: +t.getAttribute("y"), x0: b.x, w: b.width, fs: b.height, shift: 0 });
    }
    const rows = [];                                 // one row = the syllables of one verse under one staff of one system
    for (const { sys, items } of perStaff.values()) {
      items.sort((a, b) => a.y - b.y);
      let cur = null;
      for (const it of items) { if (!cur || it.y - cur.items[cur.items.length - 1].y > 60) { cur = { sys, items: [] }; rows.push(cur); } cur.items.push(it); }
    }
    const svgScale = (e) => { const svg = e.ownerSVGElement, vb = svg.viewBox.baseVal; return vb && vb.width ? svg.getBoundingClientRect().width / vb.width : 1; };
    const limits = new Map();
    for (const { sys, items } of rows) {
      stat.rows++;
      if (!limits.has(sys)) { let lo = Infinity, hi = -Infinity; for (const m of sys.querySelectorAll("g.measure")) { const b = m.getBBox(); lo = Math.min(lo, b.x); hi = Math.max(hi, b.x + b.width); } limits.set(sys, [lo, hi]); }
      const [lo, hi] = limits.get(sys);
      items.sort((a, b) => a.x0 - b.x0);
      const gap = (it) => it.hyphen || it.rects.length ? 168 : 0.16 * it.fs;              // room for a hyphen, or a thin space
      // least total movement such that p[i+1] >= p[i] + w[i] + gap[i]:  with d[i] = the required distance from the first
      // syllable, q[i] = p[i] - d[i] must not decrease; q is the isotonic regression of x[i] - d[i] (pool adjacent violators)
      const d = [0];
      for (let i = 1; i < items.length; i++) d.push(d[i - 1] + items[i - 1].w + gap(items[i - 1]));
      const blocks = [];
      items.forEach((it, i) => {
        blocks.push({ sum: it.x0 - d[i], n: 1, from: i });
        while (blocks.length > 1) {
          const b2 = blocks[blocks.length - 1], b1 = blocks[blocks.length - 2];
          if (b1.sum / b1.n <= b2.sum / b2.n) break;
          blocks.splice(blocks.length - 2, 2, { sum: b1.sum + b2.sum, n: b1.n + b2.n, from: b1.from });
        }
      });
      const qmax = hi - items[items.length - 1].w - d[items.length - 1], qmin = lo;
      if (qmax < qmin) stat.stuck++;                                                // the row is wider than its system
      for (const bl of blocks) {
        const q = clamp(bl.sum / bl.n, qmin, Math.max(qmin, qmax));
        for (let i = bl.from; i < bl.from + bl.n; i++) items[i].shift = q + d[i] - items[i].x0;
      }
      for (let i = 0; i < items.length; i++) {
        const it = items[i], nxt = items[i + 1];
        if (Math.abs(it.shift) >= 0.5) {
          it.t.setAttribute("x", String(+it.t.getAttribute("x") + it.shift));
          stat.moved++; stat.maxShiftPx = Math.max(stat.maxShiftPx, Math.abs(it.shift) * svgScale(it.t));
        }
        if (it.hyphen && nxt && it.rects.length <= 1) {
          // Verovio omits the dash when the original spacing is tight.
          let dash = it.rects[0];
          if (!dash) {
            const em = parseFloat(it.t.querySelector("tspan[font-size]").getAttribute("font-size"));
            dash = document.createElementNS(it.t.namespaceURI, "rect");
            dash.setAttribute("width", 0.19 * em);
            dash.setAttribute("height", 0.052 * em);
            dash.setAttribute("y", it.y - 0.25 * em);
            it.t.after(dash);
          }
          dash.setAttribute("x", (it.x0 + it.shift + it.w + nxt.x0 + nxt.shift - dash.width.baseVal.value) / 2);
        } else {
          const dx = nxt ? (it.shift + nxt.shift) / 2 : it.shift;
          for (const r of it.rects) r.setAttribute("x", String(+r.getAttribute("x") + dx));
        }
      }
    }
    stat.maxShiftPx = Math.round(stat.maxShiftPx * 10) / 10;
    return stat;
  }
  shown() { requestAnimationFrame(() => { this._laidW = 0; this._relayout(); this._sizeBar(); }); }   // back from the start screen
  _relayout() {
    if (!this.tk || !this.xml || !this.wrap.offsetParent) return;      // hidden: drawn when shown again
    const w = this.wrap.clientWidth; if (Math.abs(w - (this._laidW || 0)) < 12) return;
    this._laidW = w; this._renderScore(); this._moveCursor(true);
  }
  _byId(id) { let e = this.idToEl.get(id); if (!e || !e.isConnected) { e = document.getElementById(id); if (e) this.idToEl.set(id, e); } return e; }

  _buildParts() {
    const old = this.mix;
    this.parts = this.newParts;
    const voices = this.parts.filter((p) => p.kind === "voice");
    let ch = 0;
    this.parts.forEach((p, i) => {
      if (ch === 9 || ch === CLICK_CH) ch++;
      p.ch = ch++;
      const prev = old[p.name];
      p.vol = prev ? prev.vol : 85; p.solo = prev ? prev.solo : false; p.mute = prev ? prev.mute : false;
      p.pan = prev ? prev.pan : (p.kind === "piano" || voices.length < 2 ? 0 : -0.35 + 0.7 * voices.indexOf(p) / (voices.length - 1));
    });
    this.mix = Object.fromEntries(this.parts.map((p) => [p.name, p]));
    if (!this.parts.some((p) => p.name === this.myPart)) this.myPart = (voices[0] || this.parts[0]).name;
    this.voicesEl.replaceChildren(...this.parts.map((p) => el("button", { class: "sp-btn sp-chip sp-voice", type: "button", role: "radio", "data-part": p.name,
      "aria-checked": String(p.name === this.myPart), onclick: () => this.setMyPart(p.name) }, p.name)));
    this.partsEl.innerHTML = "";
    for (const p of this.parts) {
      const vol = el("input", { type: "range", min: 0, max: 100, value: p.vol, "aria-label": `${p.name} volume`, oninput: () => { p.vol = +vol.value; this.applyMix(); } });
      const solo = el("button", { type: "button", class: "sp-btn sp-sm sp-solo", "aria-pressed": p.solo, "aria-label": "Solo " + p.name, title: "Solo", onclick: () => { p.solo = !p.solo; this.applyMix(); } }, "Solo");
      const mute = el("button", { type: "button", class: "sp-btn sp-sm sp-mute", "aria-pressed": p.mute, "aria-label": "Mute " + p.name, title: "Mute", onclick: () => { p.mute = !p.mute; this.applyMix(); } }, "Tacet");
      const ramp = el("div", {class: "sp-hairpin"}, vol), dynamic = el("span", {class: "sp-dynamic", "aria-hidden": "true"});
      p.ui = { vol, solo, mute, ramp, dynamic };
      this.partsEl.append(el("div", { class: "sp-part", "data-part": p.name }, el("span", { class: "sp-pname", title: p.name }, p.name.replace(/^(?:Soprano|Alto|Tenor|Bass)(?=\s|$)/i, (name) => name[0])), ramp, dynamic, solo, mute));
    }
    this.applyMix();
  }

  // ---------- mixer: system-level channel gain/pan on the running synthesiser (survives loop wraps, no re-render)
  gainOf(p) {
    const solos = this.parts.some((x) => x.solo);
    const audible = !p.mute && (!solos || p.solo);
    return audible ? Math.pow(p.vol / 100, 2) * (p.kind === "piano" ? 1 : 1.15) : 0;
  }
  applyMix() {
    this._mixInk();
    for (const p of this.parts) {
      if (p.ui) {
        const { ramp, dynamic } = p.ui;
        if (ramp.dataset.level !== String(p.vol)) {
          ramp.dataset.level = p.vol;
          ramp.querySelector("svg")?.remove();
          ramp.prepend(hairpin(p.vol));
          dynamic.textContent = ["ppp", "pp", "p", "mp", "mf", "f", "ff"][Math.min(6, Math.floor(p.vol * 7 / 100))];
        }
        p.ui.vol.value = p.vol; p.ui.solo.setAttribute("aria-pressed", p.solo); p.ui.mute.setAttribute("aria-pressed", p.mute);
        p.ui.vol.closest(".sp-part").classList.toggle("sp-off", this.gainOf(p) === 0);
      }
      const c = this.audio.synth?.midiChannels?.[p.ch];
      if (c) { c.setSystemParameter("gain", this.gainOf(p)); c.setSystemParameter("pan", p.pan); }
    }
  }
  preset(kind) {
    const mine = this.myPart;
    for (const p of this.parts) {
      p.solo = false; p.mute = false;
      const others = this.parts.filter((x) => x.kind === "voice" && x.name !== mine);
      if (kind === "equal") { p.vol = 85; p.pan = p.kind === "voice" ? this._spread(p) : 0; }
      else if (kind === "loud") {
        if (p.name === mine) { p.vol = 100; p.pan = 0; } else { p.vol = p.kind === "piano" ? 30 : 28; p.pan = p.kind === "piano" ? 0 : (others.length < 2 ? 0.6 : -0.8 + 1.6 * others.indexOf(p) / (others.length - 1)); }
      } else if (kind === "only") { p.vol = 100; p.pan = 0; p.mute = p.name !== mine; }
      else if (kind === "without") { p.vol = 85; p.pan = p.kind === "piano" ? 0 : this._spread(p); p.mute = p.name === mine; }
    }
    this.root.dataset.preset = kind;
    for (const b of this.hearEl.children) b.setAttribute("aria-checked", String(b.dataset.preset === kind));
    this.hearSel.value = kind;
    this._hearPictures();
    this.applyMix();
  }
  _spread(p) { const v = this.parts.filter((x) => x.kind === "voice"); return v.length < 2 ? 0 : -0.35 + 0.7 * v.indexOf(p) / (v.length - 1); }

  // ---------- time bases.  ticks <-> seconds at scale 1 (the sequencer's playbackRate applies the tempo scale)
  secOfTick(t) {
    let s = 0, tick = 0, dt = this.tempoMap[0].secPerTick;
    for (const m of this.tempoMap) { if (m.tick >= t) break; s += (m.tick - tick) * dt; tick = m.tick; dt = m.secPerTick; }
    return s + (t - tick) * dt;
  }
  tickOfSec(sec) {
    let s = 0, tick = 0, secPerTick = this.tempoMap[0].secPerTick;
    for (const m of this.tempoMap) {
      const dt = (m.tick - tick) * secPerTick;
      if (m.tick > 0 && s + dt >= sec) break;
      s += dt; tick = m.tick; secPerTick = m.secPerTick;
    }
    return tick + (sec - s) / secPerTick;
  }
  qbpm() { return this.tempoMap[0].bpm; }
  _updateTempoOut() {
    const b = this.tempoMap ? this.qbpm() * this.scale : null;
    const span = this._beatLength();
    const unit = ({2:"half", 1.5:"dotted quarter", 1:"quarter", 0.5:"eighth", 0.25:"sixteenth"})[span] || "beat";
    const beat = b ? `${unit} note = ${Math.round(b / span)}` : "";
    this.rod.querySelector("svg")?.remove();
    this.rod.prepend(speedRod(b ? this.qbpm() / span : 90, this.scale));
    const pct = Math.round(this.scale * 100) + "%";
    this.tempoOut.replaceChildren(pct);
    if (beat) {
      const symbol = Edit.LENGTHS.find(l => l.q === span);
      this.tempoOut.append(" · ", symbol ? noteValue(symbol) : unit, ` ${this.assumed ? "≈" : "="} ${Math.round(b / span)}`);
    }
    this.tempoOut.title = pct + (beat ? " · " + beat + (this.assumed ? " (assumed)" : "") : "");
    this.tempoOut.setAttribute("aria-label", this.tempoOut.title);
    this.tempoPct.textContent = `${Math.round(this.scale * 100)}%`;
  }
  _beatLength() {
    const { unit, count } = this.meter || { unit: 4, count: 4 };
    return unit === 8 && count % 3 === 0 && count > 3 ? 1.5 : 4 / unit;
  }
  _setTempo(s) {
    this.scale = clamp(s, 0.25, 2); this.tempo.value = Math.round(this.scale * 100); this._updateTempoOut();
    if (this.audio.seq) this.audio.seq.playbackRate = this.scale;      // live, no re-render, no server
    this.root.dataset.tempo = String(this.scale);
  }

  // ---------- the MIDI the sequencer plays (rebuilt only when the score, loop, key, sound, or metronome changes)
  _programOf(p, myPart = this.myPart) {
    if (p.kind === "piano" || this.soundMode === "all-piano") return PIANO_PROGRAM;
    if (this.soundMode === "my-piano" && p.name === myPart) return PIANO_PROGRAM;
    return p.defaultProgram ?? PIANO_PROGRAM;
  }
  _beatNotes(offsetTick = 0) {
    const { count, unit } = this.meter, compound = unit === 8 && count % 3 === 0 && count > 3;
    const beatQ = compound ? 1.5 : 4 / unit, beatTicks = beatQ * this.ppq;
    const out = [];
    for (const m of this.measures) {
      const mStart = Math.round(m.q * this.ppq), mEnd = Math.round(m.qEnd * this.ppq);
      for (let i = 0; ; i++) {
        const t = Math.round(mStart + i * beatTicks);
        if (t >= mEnd - 2) break;
        out.push({ t0: t + offsetTick, t1: t + offsetTick + Math.round(this.ppq / 8), pitch: i === 0 ? CLICK_HI : CLICK_LO, vel: i === 0 ? 115 : 80 });
      }
    }
    return out;
  }
  _bpmAtTick(tick) {
    let bpm = this.tempoMap[0].bpm;
    for (const m of this.tempoMap) { if (m.tick > tick) break; bpm = m.bpm; }
    return bpm;
  }
  _countInMeta() {
    const { count, unit } = this.meter, compound = unit === 8 && count % 3 === 0 && count > 3;
    const n = compound ? count / 3 : count, beatQ = compound ? 1.5 : 4 / unit;
    const beatTicks = Math.round(beatQ * this.ppq);
    return { n, beatQ, beatTicks, cinTicks: n * beatTicks };
  }
  _loopTicks() {
    const a = this.measures[this.loop.a - 1], b = this.measures[this.loop.b - 1];
    return a && b ? { start: Math.round(a.q * this.ppq), end: Math.round(b.qEnd * this.ppq) } : null;
  }
  _clampLoop(syncInputs = true) {
    const n = this.measures.length || 1;
    this.loop.a = clamp(this.loop.a, 1, n); this.loop.b = clamp(Math.max(this.loop.b, this.loop.a), 1, n);
    this.loopA.max = this.loopB.max = n; this.loopOn.checked = this.loop.on;
    // a field the user just edited keeps what they typed (the other one follows only when the loop was set another way)
    if (syncInputs) { this.loopA.value = this.loop.a; this.loopB.value = this.loop.b; }
  }
  _smf(extra = {}) {
    const tr = this.transpose || 0;
    const meta = this._countInMeta();
    const hasCin = !!this.countIn;
    const cinTicks = hasCin ? meta.cinTicks : 0;
    this._seqHasCountIn = hasCin;
    const lp = this.loop.on ? this._loopTicks() : null;
    const L0 = lp ? lp.start : 0;
    const L1 = lp ? lp.end : Math.round(this.totalQ * this.ppq);
    const bpm0 = this._bpmAtTick(L0);
    const tempos = [{ tick: 0, bpm: bpm0 }];
    // Anchor tick cinTicks with a same-tempo meta event so setTimeTo(cinSec) never skips a leading rest.
    if (cinTicks > 0) tempos.push({ tick: cinTicks, bpm: bpm0 });
    for (const t of this.tempoMap) {
      if (t.tick > L0 && t.tick < L1) tempos.push({ tick: t.tick - L0 + cinTicks, bpm: t.bpm });
    }
    const channels = this.parts.map((p) => ({
      ch: p.ch, program: this._programOf(p), volume: 100, pan: 64,
      notes: p.notes
        .filter((x) => !lp || (x.t0 >= L0 && x.t0 < L1))
        .map((x) => ({
          t0: x.t0 - L0 + cinTicks,
          t1: Math.max((lp ? Math.min(x.t1, L1) : x.t1) - L0 + cinTicks, x.t0 - L0 + cinTicks + 1),
          pitch: clamp(x.pitch + tr, 0, 127), vel: x.vel,
        })),
    }));
    const clicks = [];
    const clickDur = Math.max(1, Math.round(this.ppq / 8));
    if (hasCin) {
      for (let i = 0; i < meta.n; i++) {
        clicks.push({ t0: i * meta.beatTicks, t1: i * meta.beatTicks + clickDur, pitch: i === 0 ? CLICK_HI : CLICK_LO, vel: i === 0 ? 120 : 90 });
      }
    }
    if (this.metronome) {
      for (const b of this._beatNotes(0)) {
        if (!lp || (b.t0 >= L0 && b.t0 < L1)) clicks.push({ ...b, t0: b.t0 - L0 + cinTicks, t1: b.t1 - L0 + cinTicks });
      }
    }
    if (clicks.length) channels.push({ ch: CLICK_CH, program: CLICK_PROGRAM, volume: 110, pan: 64, notes: clicks });
    const seqSecPerTick0 = Math.round(60e6 / bpm0) / (1e6 * this.ppq);
    this._seqCinSec = cinTicks * seqSecPerTick0;
    this._seqBeatSec = meta.beatTicks * seqSecPerTick0;
    this._seqCountBeats = meta.n;
    this._seqBaseSec = this.secOfTick(L0);
    this._seqStartQ = L0 / this.ppq;
    const endTick = lp ? cinTicks + (L1 - L0) + this.ppq : cinTicks + Math.round(this.totalQ * this.ppq) + this.ppq;
    const loop = lp ? { start: cinTicks, end: cinTicks + (L1 - L0) } : null;
    return writeSmf({ ppq: this.ppq, tempos, timesig: { num: this.meter.count, den: this.meter.unit }, channels, loop, endTick, ...extra });
  }
  async _loadSequence() {
    const a = this.audio; await a.init();
    const v = ++this.seqVersion;
    if (this.parts.some((p) => !CORE_PROGRAMS.has(this._programOf(p)))) await a.ensureInstruments();
    if (v !== this.seqVersion) return;
    await a.loadSong(this._smf());
    if (v !== this.seqVersion) return;
    a.seq.loopCount = this.loop.on ? 1e9 : 0;
    a.seq.playbackRate = this.scale;
    for (const p of this.parts) a.synth.programChange(p.ch, this._programOf(p));
    a.setClickChannel();
    this.applyMix();
  }
  _setLoop(patch, syncInputs = true) {
    Object.assign(this.loop, patch); this._clampLoop(syncInputs); this._drawLoop();
    return this._enqueue(() => this._reloadForLoop(), "Could not change the loop: ");
  }
  async _reloadForLoop() {
    if (!this.xml || !this.audio.synth) return;
    const wasPlaying = this.playing, q = this.currentQ();
    if (wasPlaying) this._pauseNow();
    await this._loadSequence();
    this.posQ = (this.loop.on && (q < this.measures[this.loop.a - 1].q || q >= this.measures[this.loop.b - 1].qEnd)) ? this.measures[this.loop.a - 1].q : q;
    this._seekToQ(this.posQ);
    if (wasPlaying) await this._play();
  }
  _drawLoop() {
    this.wrap.querySelectorAll(".sp-loopbox").forEach((d) => d.remove());
    this.root.classList.toggle("sp-looping", this.loop.on);
    const n = this.measures.length;
    this.progLoop.hidden = !this.loop.on || !n;
    if (this.loop.on && n) Object.assign(this.progLoop.style, { left: `${100 * (this.loop.a - 1) / n}%`, width: `${100 * (this.loop.b - this.loop.a + 1) / n}%` });
    if (!this.loop.on || !this.measureEls) return;
    const w = this.wrap.getBoundingClientRect();
    for (const m of this.measures.slice(this.loop.a - 1, this.loop.b)) {
      const e = this.measureEls.get(m.id); if (!e) continue;
      const r = e.getBoundingClientRect();
      this.wrap.append(el("div", { class: "sp-loopbox", "data-first": String(m.n === this.loop.a), "data-last": String(m.n === this.loop.b), style: `left:${r.left - w.left}px;top:${r.top - w.top}px;width:${r.width}px;height:${r.height}px` }));
    }
  }
  // ---------- doubt, shown where it is: tinted bars, and a mark where lyric lines were left out on purpose
  _myPartIdx() { return Math.max(0, this.parts.findIndex((p) => p.name === this.myPart)); }
  // the bars to check for my part: flagged by the checks (for any part, or for mine) and not yet marked as checked
  _flagged() {
    const pi = this._myPartIdx(), n = this.measures.length;
    return (this.doubts?.bars || []).filter((x) => x.bar >= 1 && x.bar <= n && (!x.parts || x.parts.includes(pi)) && !this.checked.has(pi + ":" + x.bar));
  }
  _isFlagged(bar) { return this._flagged().some((x) => x.bar === bar); }
  _drawDoubts() {
    this.wrap.querySelectorAll(".sp-doubtbox, .sp-checked").forEach((d) => d.remove());
    this._hideNote();
    const d = this.doubts, n = this.measures.length;
    const flagged = this._flagged(), omitted = (d?.omitted || []).filter((x) => x.bar >= 1 && x.bar <= n);
    const nb = flagged.length, bits = [];
    const mine = this.parts.length > 1 ? ` in ${this.myPart}` : "";
    if (nb) bits.push(nb === 1 ? `1 bar to check${mine}.` : `${nb} bars to check${mine}.`);
    else if ((d?.bars || []).length) bits.push(`No bars left to check${mine}.`);

    const done = [...this.checked].map(key => key.split(":").map(Number))
      .filter(([pi, bar]) => pi === this._myPartIdx() && bar <= n).map(([, bar]) => bar).sort((a, b) => a - b);
    if (done.length) bits.push(`Checked${mine}: ${done.join(", ")}.`);
    const ranges = omitted.map(({ bar, bars }) => {
      const end = Math.min(n, bar + bars - 1);
      return end > bar ? `${bar}–${end}` : String(bar);
    });
    const gaps = ranges.length ? `Lyrics omitted in ${ranges.length === 1 && omitted[0].bars === 1 ? "bar" : "bars"} ${ranges.join(", ")}.` : "";
    if (gaps) bits.push(gaps);
    this.scoreEl.setAttribute("aria-label", gaps ? "Score. " + gaps : "Score");
    this.legendText.textContent = bits.join(" ");
    this.undoChip.hidden = !this.ops.length;
    this.undoChip.textContent = this.ops.length === 1 ? "Undo 1 fix" : `Undo ${this.ops.length} fixes`;
    this.legendText.hidden = !bits.length;
    this.checksEl.hidden = !bits.length && !this.checksBody.childElementCount;
    if (!this.measureEls) return;
    const w = this.wrap.getBoundingClientRect();
    const myStaves = this.view === "full" && this.parts.length > 1 ? this._myStaves() : null;
    const boxOf = (g) => {       // the bar, or in the full score the staves of my part in it (with their words)
      const st = myStaves ? [...g.querySelectorAll("g.staff[data-n]")].filter((s) => myStaves.has(s.getAttribute("data-n"))) : [];
      if (!st.length) {
        const mr = g.getBoundingClientRect(), line = g.querySelector("g.staff > path");
        if (!line || myStaves) return mr;
        const mid = mr.left + mr.width / 2;
        let top = line.getBoundingClientRect().top - 4;
        for (const mark of g.querySelectorAll("g.note, g.rest, g.beam, g.slur, g.tie, g.artic, g.fermata, g.clef, g.keySig, g.meterSig")) {
          const r = mark.getBoundingClientRect();
          if (r.left < mid + 8 && r.right > mid - 8) top = Math.min(top, r.top);
        }
        return { left: mr.left, width: mr.width, top, height: mr.bottom - top };
      }
      const rs = st.map((s) => s.getBoundingClientRect()), mr = g.getBoundingClientRect();
      const top = Math.min(...rs.map((r) => r.top)) - 4, bottom = Math.max(...rs.map((r) => r.bottom)) + 4;
      return { left: mr.left, right: mr.right, width: mr.width, top, bottom, height: bottom - top };
    };
    for (const x of flagged) {
      const g = this.measureEls.get(this.measures[x.bar - 1].id); if (!g) continue;
      const r = boxOf(g);
      this.wrap.append(el("div", { class: "sp-doubtbox", "data-bar": x.bar, style: `left:${r.left - w.left}px;top:${r.top - w.top}px;width:${r.width}px;height:${r.height}px` }, el("span", { class: "sp-doubt-badge" }, "?")));
    }
    if (this.justChecked?.part === this._myPartIdx()) {
      const g = this.measureEls.get(this.measures[this.justChecked.bar - 1]?.id);
      if (!g) return;
      const r = boxOf(g);
      this.wrap.append(el("span", {class: "sp-checked", style: `left:${r.left - w.left + r.width / 2}px;top:${r.top - w.top}px`}, "✓"));
    }
  }
  // what is wrong with bar n, in the words the server sent (empty string when the checks found nothing there)
  doubtSay(n, withOmitted = true) {
    const out = [];
    const b = (this.doubts?.bars || []).find((x) => x.bar === n); if (b) out.push(b.say);
    if (withOmitted) for (const o of this.doubts?.omitted || []) if (n >= o.bar && n < o.bar + o.bars) { out.push(o.say); break; }
    return out.join(" ");
  }
  _hideNote() { this.noteEl.hidden = true; this._noteBar = null; }
  _startSelecting() {
    if (this._panelIsSheet()) this.toggleMore(false);
    this.selecting = { step: 0 }; this.root.classList.add("sp-selecting");
    this.selectBtn.textContent = "First bar";
    this._toast("First bar");
    this._scrollTo(this.wrap, 56, this._panelIsSheet());
  }
  _endSelecting(msg) { this.selecting = null; this.root.classList.remove("sp-selecting"); this.selectBtn.textContent = "Mark bars"; this._toast(msg); }
  _barAt(x, y) {   // the bar under a point, by geometry: a click between the staff lines (which hits the svg, not the bar) counts too
    return this.measures.find((m) => { const g = this.measureEls?.get(m.id); if (!g) return false; const r = g.getBoundingClientRect(); return x >= r.left && x <= r.right && y >= r.top && y <= r.bottom; });
  }
  _onScoreClick(e) {
    if (this._lpFired) { this._lpFired = false; return; }      // a long press has already opened the bar
    const m = this._barAt(e.clientX, e.clientY);
    if (!m) return;
    if (this.selecting) {
      if (this.selecting.step === 0) { this.selecting = { step: 1, a: m.n }; this.selectBtn.textContent = "Last bar"; this._toast("Last bar"); return; }
      const a = Math.min(this.selecting.a, m.n), b = Math.max(this.selecting.a, m.n);
      this._endSelecting(a === b ? `Bar ${a}` : `Bars ${a}–${b}`);
      this._setLoop({ on: true, a, b }); return;
    }
    if (e.shiftKey && this.loop.a) { this._setLoop({ on: true, b: Math.max(m.n, this.loop.a) }); return; }
    this.seekBar(m.n);
    if (this.sheet || (!this.playing && this._isFlagged(m.n))) this.openSheet(m.n);   // paused, a tinted bar opens its close-up; with the close-up open, a tap moves it
    else if (this.playing && this._isFlagged(m.n)) this._toast("Pause, then tap the bar");
  }
  // press and hold (or right click) on any bar opens its close-up
  _wireLongPress() {
    const cancel = () => { clearTimeout(this._lp?.t); this._lp = null; };
    this.wrap.addEventListener("pointerdown", (e) => {
      if (e.pointerType === "mouse" && e.button !== 0) return;
      cancel();
      const x = e.clientX, y = e.clientY;
      this._lp = { x, y, t: setTimeout(() => { const m = this._barAt(x, y); if (m && !this.selecting) { this._lpFired = true; this.seekBar(m.n); this.openSheet(m.n); } this._lp = null; }, 480) };
    });
    this.wrap.addEventListener("pointermove", (e) => { if (this._lp && Math.hypot(e.clientX - this._lp.x, e.clientY - this._lp.y) > 10) cancel(); });
    for (const ev of ["pointerup", "pointercancel", "pointerleave"]) this.wrap.addEventListener(ev, cancel);
    this.wrap.addEventListener("contextmenu", (e) => { e.preventDefault(); const m = this._barAt(e.clientX, e.clientY); if (m && !this.selecting) { this.seekBar(m.n); this.openSheet(m.n); } });
  }

  // ---------- the score as the singer corrects it: the server's reading (base) plus the fixes (ops), see edit.js
  _newScan() {   // a new upload: nothing of the last one carries over
    this.root.classList.add("sp-reading");
    clearTimeout(this.checkTimer); this.justChecked = null;
    this.ops = []; this.opSeq = 0; this.checked = new Set(); this.sources = { bars: [], systems: {}, images: {}, parts: {}, pages: [] }; this.imgs = new Map();
    this.workDoc = null; this.baseXml = null; this.baseDoc = null; this.doubts = null; this.transpose = 0;
    this.checksEl.hidden = true; this.checksBody.replaceChildren(); this.toggleMore(false);
    if (this.trOut) this.trOut.textContent = "Original";
    this.root.dataset.transpose = "0";
    this.closeSheet();
  }
  _mergeSources(s) {
    const o = this.sources;
    this.sources = { bars: s.bars || [], systems: { ...o.systems, ...(s.systems || {}) }, images: { ...o.images, ...(s.images || {}) }, parts: s.parts || o.parts, pages: s.pages || [] };
    if (this.sheet) this._drawSource(this.sheet.bar);
  }
  _derive(xml) {
    const r = Edit.build(xml, this.ops);
    this.baseXml = xml; this.baseDoc = Edit.tag(Edit.parse(xml)); this.workDoc = r.doc; this.ops = r.kept;
    return { render: Edit.serialize(r.doc), dropped: r.dropped };
  }
  editable() { return !!this.workDoc && this.workDoc.querySelectorAll("score-partwise > part").length === this.parts.length; }

  // ---------- the bar sheet: your page next to the engraved bar, and the quick fixes
  _buildSheet() {
    const btn = (cls, label, text, fn) => el("button", { class: `sp-btn ${cls}`, type: "button", "aria-label": label, title: label, onclick: fn }, text);
    this.sheetTitle = el("h3", { class: "sp-sheet-title" });
    this.srcCanvas = el("canvas", { class: "sp-src-canvas" });
    this.srcMsg = el("p", { class: "sp-src-msg" });
    this.srcBox = el("div", { class: "sp-src-box" }, this.srcCanvas);
    this.srcFig = el("figure", { class: "sp-fig sp-src" }, el("figcaption", {}, "Your page"), this.srcBox, this.srcMsg);
    this.engEl = el("div", { class: "sp-eng-svg" });
    this.engMsg = el("p", { class: "sp-src-msg" });
    this.engFig = el("figure", { class: "sp-fig sp-eng" }, el("figcaption", {}, "Scan"), this.engEl, this.engMsg);
    this.prevBtn = btn("sp-prev", "Previous note", "‹", () => this._moveSel(-1));
    this.nextBtn = btn("sp-next", "Next note", "›", () => this._moveSel(1));
    this.upBtn = btn("sp-up", "Higher", "↑", () => this._fixSel((id) => ({ t: "step", id, d: 1 })));
    this.downBtn = btn("sp-down", "Lower", "↓", () => this._fixSel((id) => ({ t: "step", id, d: -1 })));
    this.sharpBtn = btn("sp-sharp", "Sharp", "♯", () => this._fixSel((id) => ({ t: "acc", id, a: 1 })));
    this.flatBtn = btn("sp-flat", "Flat", "♭", () => this._fixSel((id) => ({ t: "acc", id, a: -1 })));
    this.lenBtns = Edit.LENGTHS.map((L) => el("button", { class: "sp-btn sp-len", type: "button", "data-q": L.q, "aria-pressed": "false", onclick: () => this._fixSel((id) => ({ t: "len", id, q: L.q })) }, noteValue(L)));
    this.lenBtns.forEach((button, i) => button.setAttribute("aria-label", Edit.LENGTHS[i].label));
    this.restBtn = btn("sp-torest", "Make this note a rest", "Make rest", () => this._fixSel((id) => ({ t: "rest", id })));
    this.delBtn = btn("sp-del", "Remove this note", "Remove", () => this._fixSel((id) => ({ t: "del", id })));
    this.addRestBtn = btn("sp-addrest", "Add a rest after this note", "Add rest", () => this._fixSel((id) => ({ t: "addrest", id, qs: this._restLengths(), nid: ++this.opSeq * 100 })));
    this.fillEl = el("p", { class: "sp-fill", role: "status", "aria-live": "polite" });
    this.editEl = el("div", { class: "sp-edit" },
      el("div", { class: "sp-edit-row sp-edit-pitch" }, this.prevBtn, this.nextBtn, this.upBtn, this.downBtn, this.sharpBtn, this.flatBtn),
      el("div", { class: "sp-edit-row sp-edit-len", role: "group", "aria-label": "Length" }, ...this.lenBtns),
      el("div", { class: "sp-edit-row" }, this.restBtn, this.delBtn, this.addRestBtn), this.fillEl);
    this.sheetUndo = btn("sp-sheet-undo", "Undo the last fix", "Undo", () => this.undo());
    this.checkBtn = btn("sp-check-bar", "Mark this bar as checked", "Checked ✓", () => this.markChecked());
    this.nextFlagBtn = btn("sp-next-flag", "Go to the next tinted bar", "Next tinted ›", () => this._nextFlagged());
    this.closeBtn = btn("sp-sheet-close", "Close", "✕", () => this.closeSheet());
    this.playBarBtn = btn("sp-play-bar", "Play this bar", "", () => this.sheet && this._enqueue(() => this._audition(this.sheet.bar), "Could not play the bar: "));
    this.playBarBtn.append(metronome());
    this.sheetEl = el("section", { class: "sp-sheet", hidden: true, role: "dialog", "aria-label": "Check a bar" },
      el("div", { class: "sp-sheet-head" }, this.sheetTitle, this.playBarBtn, this.nextFlagBtn, this.closeBtn),
      el("div", { class: "sp-scroll" }, el("div", { class: "sp-compare" }, this.srcFig, this.engFig), this.noteEl), this.editEl,
      el("div", { class: "sp-sheet-foot" }, this.sheetUndo, this.checkBtn));
    this.engEl.addEventListener("click", (e) => this._onEngClick(e));
  }
  openSheet(n) {
    if (!this.measures.length) return;
    n = clamp(n, 1, this.measures.length);
    const same = this.sheet && this.sheet.bar === n;
    this.sheet = { bar: n, sel: same ? this.sheet.sel : null, msg: same ? this.sheet.msg : "" };
    this.sheetEl.hidden = false; this.root.classList.add("sp-sheeting");
    this._renderSheet();
    this._clearOfSheet(n);
  }
  closeSheet() { if (!this.sheet && this.sheetEl.hidden) return; this.sheet = null; this.sheetEl.hidden = true; this.root.classList.remove("sp-sheeting"); document.body.style.paddingBottom = this.barH && this._pageScrolls() ? this.barH + 12 + "px" : ""; }
  _clearOfSheet(n) {
    if (!this._panelIsSheet()) return;   // the tapped bar must stay in view above the sheet
    requestAnimationFrame(() => {
      const m = this.measures[n - 1], g = m && this.measureEls?.get(m.id); if (!g || this.sheetEl.hidden) return;
      const sh = this.sheetEl.getBoundingClientRect().height;
      document.body.style.paddingBottom = (this.barH || 0) + sh + 16 + "px";   // the end of the page stays reachable
      const r = g.getBoundingClientRect(), free = innerHeight - (this.barH || 0) - sh - 12;
      if (r.bottom > free) scroller().scrollBy({ top: r.bottom - free, behavior: "auto" });
      else if (r.top < 56) scroller().scrollBy({ top: r.top - 56, behavior: "auto" });
    });
  }
  _renderSheet() {
    const sh = this.sheet; if (!sh) return;
    const n = sh.bar, say = this.doubtSay(n, false), flagged = this._isFlagged(n);
    this.sheetTitle.textContent = `Bar ${n}` + (this.parts.length > 1 ? ` · ${this.myPart}` : "");
    const kinds = this._flagged().find(x => x.bar === n)?.kinds;
    sh.words = kinds?.length && kinds.every(k => k === "lyrics");
    const reasons = { lyrics: "Word without a note", length: "Uneven bar length", repaired: "Parts realigned", photo: "Unclear photo" };
    this.noteText.textContent = reasons[kinds?.[0]] || "Readings disagree";
    this.noteText.title = say;
    this.noteText.setAttribute("aria-label", say);
    this.noteEl.hidden = !(flagged && say); this._noteBar = n;
    this.checkBtn.hidden = !flagged;
    this.nextFlagBtn.hidden = this._flagged().filter((x) => x.bar !== n).length === 0;
    this.sheetUndo.disabled = !this.ops.length;
    this._drawSource(n);
    this._drawEngraved(n);
  }

  // your page: the bar's box on the system strip (barmap.py), cut out and drawn big enough to read
  _image(key) {
    if (!this.imgs.has(key)) {
      const src = this.sources.images[key];
      this.imgs.set(key, src ? new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => rej(new Error("page image")); im.src = src; }) : null);
    }
    return this.imgs.get(key);
  }
  _cropOf(n) {
    const b = this.sources.bars[n - 1];
    if (!b || b.bar !== n) return null;
    const sys = this.sources.systems[b.key]; if (!sys) return null;
    if (b.unmatched) return { page: true, key: b.key, why: b.reason };
    const st = sys.staves, sp = Math.max(4, (st[0][1] - st[0][0]) / 4), slots = this.sources.parts[this.myPart];
    let y0 = 0, y1 = sys.h;
    if (slots && slots.length && st[slots[0]] && st[slots[slots.length - 1]]) {   // only the staves of my part, with the words under them
      const a = slots[0], z = slots[slots.length - 1];
      y0 = Math.max(0, st[a][0] - 3 * sp);
      y1 = z + 1 < st.length ? Math.min(sys.h, st[z + 1][0] - 3.8 * sp, st[z][1] + 6.5 * sp) : sys.h;
      y1 = Math.max(y1, Math.min(sys.h, st[z][1] + 2.5 * sp));
    }
    return { key: b.key, x0: Math.max(0, b.x0 - 0.4 * sp), x1: Math.min(sys.w, b.x1 + 0.4 * sp), y0, y1 };
  }
  async _drawSource(n) {
    const token = this._srcToken = Symbol("src"), crop = this._cropOf(n);
    const none = !this.sources.bars.length;
    this.srcFig.hidden = none;                                      // opened from a file: there is no page
    if (none) return;
    this.srcMsg.textContent = ""; this.srcBox.classList.toggle("sp-page-box", !!crop?.page);
    this.srcFig.querySelector("figcaption").textContent = crop?.page ? "Full page" : "Your page";
    const imgP = crop ? this._image(crop.key) : null;
    if (!crop || !imgP) { this.srcCanvas.width = this.srcCanvas.height = 0; this.srcMsg.textContent = "Waiting for page…"; return; }
    let img; try { img = await imgP; } catch (e) { this.srcMsg.textContent = "The page picture could not be shown."; return; }
    if (token !== this._srcToken) return;
    const cw = Math.max(200, this.srcBox.clientWidth || this.srcFig.clientWidth || 320), dpr = Math.min(2, window.devicePixelRatio || 1);
    const sx = crop.page ? 0 : crop.x0, sy = crop.page ? 0 : crop.y0, sw = crop.page ? img.naturalWidth : crop.x1 - crop.x0, sh = crop.page ? img.naturalHeight : crop.y1 - crop.y0;
    let k = cw / sw; if (!crop.page) k = clamp(k, 0.5, 3);
    let w = Math.round(sw * k), h = Math.round(sh * k);
    const maxH = crop.page ? 9999 : Math.max(110, Math.min(220, innerHeight * 0.15));
    if (h > maxH) { w = Math.round(w * maxH / h); h = Math.round(maxH); }
    const c = this.srcCanvas; c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); c.style.width = w + "px"; c.style.height = h + "px";
    const g = c.getContext("2d"); g.imageSmoothingQuality = "high"; g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height);
    g.drawImage(img, sx, sy, sw, sh, 0, 0, c.width, c.height);
    if (crop.page) this.srcMsg.textContent = `Locate bar ${n}`;
    this.lastCrop = { bar: n, key: crop.key, w, h, page: !!crop.page };
  }

  // the engraved bar: this one bar of my part as a score of its own, large; a note is chosen by touching it or with ‹ ›
  _drawEngraved(n) {
    const sh = this.sheet; this.editEl.hidden = true; this.engEl.innerHTML = ""; this.engMsg.textContent = "";
    if (!this.editable()) { this.engFig.hidden = true; return; }
    this.engFig.hidden = false;
    try {
      const doc = this.workDoc, pi = this._myPartIdx(), xml = Edit.excerpt(doc, pi, n - 1);
      this.tk2 = this.tk2 || new window.verovio.toolkit();
      const W = Math.max(240, (this.engEl.clientWidth || this.engFig.clientWidth || 320) - 8), eng = ScorePlayer.engraveOptions(Math.min(W, 480));   // always the phone's note size and spacing: a close-up
      this.tk2.setOptions({ ...eng.options, inputFrom: "musicxml", breaks: "auto", pageWidth: Math.round(W / (eng.options.scale / 100)), pageMarginLeft: 10, pageMarginRight: 10, pageMarginTop: 8, pageMarginBottom: 8 });
      if (!this.tk2.loadData(xml)) throw new Error("Verovio could not read the bar");
      setSanitizedSvg(this.engEl, this.tk2.renderToSVG(1));
      this._nudgeLyrics(this.engEl);
      if (sh.words) this.engEl.querySelectorAll("g.syl").forEach(g => g.classList.add("sp-question-word"));
    } catch (e) { console.error(e); this.engMsg.textContent = "This bar could not be drawn: " + e.message; return; }
    this.editEl.hidden = false;
    const part = this.workDoc.querySelectorAll("score-partwise > part")[this._myPartIdx()], ev = Edit.eventsOfBar(part, n - 1);
    if (!ev.some((e) => e.ids.includes(sh.sel))) sh.sel = (ev.find((e) => !e.rest) || ev[0])?.id || null;
    this._markSel();
  }
  _events() {
    const part = this.workDoc.querySelectorAll("score-partwise > part")[this._myPartIdx()];
    return Edit.eventsOfBar(part, this.sheet.bar - 1);
  }
  _onEngClick(e) {   // the nearest note across the bar (a finger is wider than a note head)
    const hits = [...this.engEl.querySelectorAll("g.note, g.rest, g.mRest")].filter((g) => /^spx?\d+$/.test(g.id));
    if (!hits.length) return;
    let best = null, bd = 1e9;
    for (const g of hits) { const r = g.getBoundingClientRect(), d = Math.abs(e.clientX - (r.left + r.right) / 2) + (e.clientY < r.top - 60 || e.clientY > r.bottom + 60 ? 200 : 0); if (d < bd) { bd = d; best = g; } }
    const ev = this._events().find((x) => x.ids.includes(best.id));
    if (ev) { this.sheet.manual = true; this.sheet.sel = ev.id; this._markSel(); }
  }
  _moveSel(d) {
    const ev = this._events(), i = ev.findIndex((x) => x.ids.includes(this.sheet.sel)), j = clamp(i + d, 0, ev.length - 1);
    if (ev[j]) { this.sheet.manual = true; this.sheet.sel = ev[j].id; this._markSel(); }
  }
  _markSel() {
    const sh = this.sheet; if (!sh) return;
    this.engEl.querySelectorAll(".sp-sel").forEach((g) => g.classList.remove("sp-sel"));
    this.engEl.querySelectorAll(".sp-selbox").forEach((g) => g.remove());
    const ev = this._events(), at = ev.findIndex((x) => x.ids.includes(sh.sel)), cur = ev[at];
    const g = cur && this.engEl.querySelector("#" + CSS.escape(cur.id));
    if (g) {
      this.engEl.classList.toggle("sp-lyrics-doubt", !!sh.words && !sh.manual);
      if (!sh.words || sh.manual) g.classList.add("sp-sel");
      const r = g.getBoundingClientRect(), w = this.engEl.getBoundingClientRect();
      this.engEl.append(el("div", { class: "sp-selbox", style: `left:${r.left - w.left - 6}px;top:${r.top - w.top - 6}px;width:${r.width + 12}px;height:${r.height + 12}px` }));
    }
    const rest = !!cur?.rest, enabled = !!cur;
    for (const b of [this.upBtn, this.downBtn, this.sharpBtn, this.flatBtn]) b.disabled = !enabled || rest;
    for (const b of [...this.lenBtns, this.restBtn, this.delBtn, this.addRestBtn]) b.disabled = !enabled;
    this.restBtn.disabled = !enabled || rest;
    this.prevBtn.disabled = at <= 0; this.nextBtn.disabled = at < 0 || at >= ev.length - 1;
    // the length of the chosen note and what the bar holds now
    if (cur) {
      const { note, part, measureIdx } = Edit.find(this.workDoc, cur.id), div = Edit.context(part, measureIdx).divisions, q = Edit.lengthOf(note, div);
      for (const b of this.lenBtns) b.setAttribute("aria-pressed", String(Math.abs(+b.dataset.q - q) < 1e-6));
      const f = Edit.fill(this.workDoc, cur.id, this.baseDoc);
      const pitch = rest ? "Rest" : Edit.nameOf(note);
      const amount = Math.abs(f.diff);
      const length = ({0.25:"¹⁄₁₆", 0.5:"⅛", 0.75:"³⁄₁₆", 1:"¼", 1.5:"⅜", 2:"½", 3:"¾", 4:"1"})[amount] || `${+(amount / 4).toFixed(4)}`;
      this.fillEl.textContent = f.ok ? (sh.msg || pitch) : `${f.diff > 0 ? "Short" : "Over"} by ${length}`;
      this.fillEl.title = `${pitch}. ${f.text}`;
      this.fillEl.dataset.ok = String(f.ok); this.fillEl.dataset.diff = String(f.diff);
    } else this.fillEl.textContent = sh.msg || "";
    this.sheetUndo.disabled = !this.ops.length;
  }
  _restLengths() {   // an added rest fills what the bar lacks (in as many rests as the list needs), else one quarter
    const f = this.sheet.sel ? Edit.fill(this.workDoc, this.sheet.sel, this.baseDoc) : null;
    const qs = f && f.diff > 0 ? Edit.decompose(f.diff) : [];
    return qs.length ? qs : [1];
  }

  // ---------- a fix: change the score, engrave it, and play the bar at once
  _fixSel(make) {
    if (!this.sheet?.sel || !this.editable()) return Promise.resolve();
    this.sheet.manual = true;
    return this._enqueue(() => this._fixNow(make(this.sheet.sel)), "Could not make the fix: ");
  }
  async _fixNow(op) {
    const sh = this.sheet; if (!sh) return;
    const r = Edit.build(this.baseXml, this.ops);
    const before = (() => { try { return Edit.nameOf(Edit.find(r.doc, op.id).note); } catch (e) { return ""; } })();
    let sel;
    try { sel = Edit.apply(r.doc, op); } catch (e) {
      if (e instanceof Edit.EditError) { sh.msg = e.message; this._markSel(); return; }
      throw e;
    }
    const after = (() => { try { return Edit.nameOf(Edit.find(r.doc, sel || op.id).note); } catch (e) { return ""; } })();
    this.ops = [...this.ops, op]; this.workDoc = r.doc;
    sh.sel = sel;
    sh.msg = { step: `${before} → ${after}`, acc: `${before} → ${after}`, del: "Note removed", addrest: "Rest added" }[op.t] || "";
    const t0 = performance.now();
    await this._showWork(true);
    const t1 = performance.now();
    await this._audition(sh.bar);
    this.lastFix = { op: op.t, engraveMs: Math.round(t1 - t0), playMs: Math.round(performance.now() - t1) };   // timing of the last fix (debug)
  }
  async _showWork(keepPosition) {
    this.pending = { xml: Edit.serialize(this.workDoc), note: null };
    await this._apply();
  }
  workXml() { return this.workDoc ? Edit.serialize(this.workDoc, true) : this.xml; }   // the score with the fixes, as the MusicXML download has it
  undo() {
    if (!this.ops.length) return Promise.resolve();
    return this._enqueue(async () => {
      const gone = this.ops[this.ops.length - 1], r = Edit.build(this.baseXml, this.ops.slice(0, -1));
      this.ops = r.kept; this.workDoc = r.doc;
      if (this.sheet) { this.sheet.msg = ""; if (gone && gone.nid != null && this.sheet.sel === "spx" + gone.nid) this.sheet.sel = null; }
      await this._showWork(true);
      if (this.sheet) await this._audition(this.sheet.bar);
    }, "Could not undo: ");
  }
  // play the one bar, once, so the fix is heard at once; the position goes back to the start of the bar
  async _audition(n) {
    const m = this.measures[n - 1]; if (!m || !this.audio.synth) return;
    if (this.playing) this._pauseNow();
    this.posQ = m.q; this._auditFrom = m.q; this._stopAtQ = m.qEnd;
    const ci = this.countIn; this.countIn = false;
    try { await this._play(); } finally { this.countIn = ci; }
  }
  markChecked() {
    if (!this.sheet) return;
    const n = this.sheet.bar, pi = this._myPartIdx();
    this.checked.add(pi + ":" + n);
    this.justChecked = { part: pi, bar: n };
    clearTimeout(this.checkTimer);
    this.checkTimer = setTimeout(() => {
      this.justChecked = null;
      this.wrap.querySelector(".sp-checked")?.remove();
    }, 2500);
    this._drawDoubts();
    const next = this._flagged().find((x) => x.bar > n) || this._flagged()[0];
    if (next) { this.seekBar(next.bar); this.openSheet(next.bar); }
    else this.closeSheet();
    this._toast("Checked");
  }
  _nextFlagged() {
    const n = this.sheet?.bar || 0, f = this._flagged(), next = f.find((x) => x.bar > n) || f[0];
    if (next) { this.seekBar(next.bar); this.openSheet(next.bar); }
  }

  // ---------- transport
  currentQ() {
    const seq = this.audio.seq;
    if (!this.playing || !seq) return this.posQ;
    const cinSec = this._seqCinSec || 0;
    if (this._countingPlay && (this._expectCountIn || seq.currentTime < cinSec - 1e-3)) return this._seqStartQ || 0;
    return this.tickOfSec((this._seqBaseSec || 0) + Math.max(0, seq.currentTime - cinSec)) / this.ppq;
  }
  _seekSequence(q) {
    // The sequencer skips events strictly before the seek time. Allow for floating-point drift at the downbeat.
    const cinSec = this._seqCinSec || 0;
    const rel = Math.max(0, this.secOfTick(q * this.ppq) - (this._seqBaseSec || 0));
    this.audio.seq.currentTime = Math.max(0, cinSec + rel - 1e-8);
  }
  _seekToQ(q) { this.posQ = q; if (this.audio.seq) this._seekSequence(q); this._updatePos(); this._moveCursor(true); }
  seekBar(n) { const m = this.measures[clamp(n, 1, this.measures.length) - 1]; if (m) this._seekToQ(m.q); }
  rewind() { const was = this.playing; if (was) this._pauseNow(); this._seekToQ(this.loop.on ? this.measures[this.loop.a - 1].q : 0); if (was) this.play(); }
  toggle() { return this.playing ? this.pause() : this.play(); }
  async play() {
    this._stopAtQ = null;                               // the play button plays on; only a fix plays a single bar
    await this.queue;                                  // a pending loop change or score update finishes first
    return this._play();
  }
  async _play() {
    if (this.playing || !this.xml || !this.audio.synth) return;
    const a = await this.audio.init();
    await a.ctx.resume();
    this.playing = true; const token = this._token = Symbol("play");
    if (this._seqHasCountIn !== !!this.countIn) {
      await this._loadSequence();
      if (this._token !== token) return;
    }
    this.playBtn.setAttribute("aria-label", "Pause"); this.root.classList.add("sp-playing");
    this.cursor.hidden = false;
    let q = this.posQ;
    if (this.loop.on) { const m = this.measures[this.loop.a - 1]; if (q < m.q || q >= this.measures[this.loop.b - 1].qEnd) q = m.q; }
    if (q >= this.totalQ - 0.01) q = 0;
    const startQ = this.measures[this.loop.on ? this.loop.a - 1 : 0]?.q ?? 0;
    const doCountIn = this.countIn && q <= startQ + 1e-6 && (this._seqCinSec || 0) > 0;
    this._countingPlay = doCountIn;
    if (doCountIn) {
      this._expectCountIn = true;
      this.counting = true; this.root.classList.add("sp-counting");
      this.posVal.textContent = "1"; this.posEl.firstChild.textContent = "Count-in";
      a.setClickChannel();
      a.seq.currentTime = 0;
    } else {
      this._expectCountIn = false;
      this.counting = false; this.root.classList.remove("sp-counting");
      this._seekSequence(q);
    }
    if (this._token !== token) return;
    a.seq.playbackRate = this.scale; a.seq.play();
    this._tick();
  }
  _pauseNow() {
    if (!this.playing) return;
    this.posQ = this.currentQ(); this.playing = false; this._token = null; this._expectCountIn = false; this._countingPlay = false;
    this.audio.seq?.pause(); this.audio.synth?.stopAll();
    this.playBtn.setAttribute("aria-label", "Play"); this.root.classList.remove("sp-playing", "sp-counting");
    this.counting = false; this.posEl.firstChild.textContent = "Bar";
  }
  pause() { this._pauseNow(); this._updatePos(); }
  _tick() {
    if (!this.playing) return;
    const seq = this.audio.seq;
    const cinSec = this._seqCinSec || 0;
    if (this._countingPlay) {
      if (this._expectCountIn && seq.currentTime < cinSec - 1e-3) this._expectCountIn = false;
      if (this._expectCountIn || (cinSec > 0 && seq.currentTime < cinSec - 1e-3)) {
        if (!this.counting) { this.counting = true; this.root.classList.add("sp-counting"); }
        const beatSec = this._seqBeatSec || 0.5;
        const beatIdx = clamp(Math.floor(Math.max(0, seq.currentTime) / beatSec) + 1, 1, this._seqCountBeats || 4);
        if (this.posEl.firstChild.textContent !== "Count-in") this.posEl.firstChild.textContent = "Count-in";
        if (this.posVal.textContent !== String(beatIdx)) this.posVal.textContent = String(beatIdx);
        requestAnimationFrame(() => this._tick());
        return;
      }
      this._countingPlay = false;
    }
    if (this.counting) { this.counting = false; this.root.classList.remove("sp-counting"); this.posEl.firstChild.textContent = "Bar"; }
    if (this._stopAtQ != null && this.currentQ() >= this._stopAtQ - 0.02) { const q0 = this._auditFrom; this._stopAtQ = null; this._pauseNow(); this._seekToQ(q0 ?? 0); return; }   // a bar played to hear a fix
    if (!this.loop.on && (seq.isFinished || seq.currentTime >= cinSec + this.secOfTick(this.totalQ * this.ppq) + 0.4)) { this._pauseNow(); this.posQ = 0; this._seekToQ(0); this._moveCursor(true); return; }
    this._moveCursor(false); this._updatePos();
    requestAnimationFrame(() => this._tick());
  }

  // ---------- cursor, highlight, position display
  _entryAt(q) {
    const e = this.viewEntries || this.entries; let lo = 0, hi = e.length - 1, r = -1;
    while (lo <= hi) { const mid = (lo + hi) >> 1; if (e[mid].q <= q + 1e-6) { r = mid; lo = mid + 1; } else hi = mid - 1; }
    return r;
  }
  barAt(q) { let n = 1; for (const m of this.measures) { if (m.q <= q + 1e-6) n = m.n; else break; } return n; }
  _updatePos() {
    if (this.counting) return;
    const b = this.barAt(this.currentQ()), n = this.measures.length;
    const beat = this.currentQ() / this._beatLength();
    const swing = (this.playing ? 19 * Math.cos(Math.PI * beat) : 0) + "deg";
    this.playBtn.style.setProperty("--swing", swing);
    if (this.sheet) this.playBarBtn.style.setProperty("--swing", swing);
    if (this.posVal.dataset.bar !== b + "/" + n || this.posVal.childElementCount === 0) {
      this.posVal.dataset.bar = b + "/" + n;
      this.posVal.classList.toggle("sp-long", n >= 100 || b >= 100);
      this.posVal.replaceChildren(el("span", {}, String(b)), " / ", el("span", {}, String(n)));
    }
    if (this._progBar === b && this._progN === n) return;
    this._progBar = b; this._progN = n;
    this.progFill.style.width = n ? `${(100 * b / n).toFixed(2)}%` : "0";
  }
  _moveCursor(force) {
    const q = this.currentQ(), i = this._entryAt(q);
    if (i === this.lastIdx && !force) return;
    this.lastIdx = i;
    for (const id of this.lastOn) this._byId(id)?.classList.remove("sp-on");
    this.lastOn = [];
    // notes sounding at q: everything switched on at or before this entry and not yet off
    const sounding = new Set();
    const E = this.viewEntries || this.entries;
    for (let k = Math.max(0, i - 40); k <= i; k++) { for (const id of E[k].on) sounding.add(id); for (const id of E[k].off) sounding.delete(id); }
    for (const id of sounding) { const n = this._byId(id); if (n) { n.classList.add("sp-on"); this.lastOn.push(id); } }
    // the line stands on the notes that start now (mine first), measured by the notehead (a note's box holds its syllable too)
    const myStaves = this.view === "full" && this.parts.length > 1 ? this._myStaves() : null;
    const pick = (els) => (myStaves && els.find((n) => myStaves.has(n.closest("g.staff")?.getAttribute("data-n")))) || els[0];
    const anchor = pick((E[i]?.on || []).map((id) => this._byId(id)).filter(Boolean)) || pick(this.lastOn.map((id) => this._byId(id)).filter(Boolean));
    const head = anchor && (anchor.querySelector(".notehead") || anchor);
    const meas = this.measureEls.get([...this.measures].reverse().find((m) => m.q <= q + 1e-6)?.id) || null;
    const ref = head || meas; if (!ref) return;
    const r = ref.getBoundingClientRect(), s = this._staffBox(ref), w = this.wrap.getBoundingClientRect();
    const x = (head ? r.left + r.width / 2 : r.left) - w.left;
    Object.assign(this.cursor.style, { left: x + "px", top: s.top - w.top + "px", height: s.height + "px" });
    if (this.playing && !this.counting) this._follow(s);
  }
  // the staves (with their words) of the bar that holds el: the cursor's height, and what is kept in view
  _staffBox(el) {
    const m = el.closest("g.measure") || el, st = [...m.querySelectorAll("g.staff")];
    if (!st.length) return (el.closest("g.system") || el).getBoundingClientRect();
    const rs = st.map((x) => x.getBoundingClientRect()), top = Math.min(...rs.map((x) => x.top)), bottom = Math.max(...rs.map((x) => x.bottom));
    return { top, bottom, height: bottom - top };
  }
  // keep the system that is playing in view above the bottom bar; a singer who scrolled by hand is left alone for a few seconds
  _follow(s) {
    if (performance.now() - (this._userScrollAt || -1e9) < 4000) return;
    if (!this._pageScrolls()) {
      const page = this.viewport.getBoundingClientRect();
      if (s.top >= page.top && s.bottom <= page.bottom) return;
      this._autoScrollAt = performance.now();
      this.viewport.scrollBy({ top: s.top - page.top - Math.max(6, (page.height - s.height) * .22), behavior: "smooth" });
      this.scrolls = (this.scrolls || 0) + 1;
      return;
    }
    const vh = innerHeight, bar = this.barH || 0, top = 12, bottom = vh - bar - (this.view === "full" ? 6 : 16);
    if (s.top >= top && s.bottom <= bottom) return;
    const want = Math.max(top, (bottom - s.height) * 0.3);   // upper part of the free area: the next bars stay below
    this._autoScrollAt = performance.now();
    scroller().scrollBy({ top: s.top - want, behavior: "smooth" });
    this.scrolls = (this.scrolls || 0) + 1;
  }

  // ---------- starting pitch cue & live mic pitch check
  _startingNote() {
    const p = this.parts.find((x) => x.name === this.myPart) || this.parts[0];
    if (!p || !p.notes.length) return null;
    const tick = Math.round(this.currentQ() * this.ppq);
    let best = null, earliest = p.notes[0];
    for (const n of p.notes) {
      if (n.t0 < earliest.t0) earliest = n;
      if (n.t0 >= tick - 4 && (!best || n.t0 < best.t0)) best = n;
    }
    const pick = best || earliest;
    return { part: p, pitch: clamp(pick.pitch + (this.transpose || 0), 0, 127) };
  }
  async playCue() {
    if (!this.audio.synth || !this.xml) return;
    const cue = this._startingNote(); if (!cue) return;
    const a = await this.audio.init();
    await a.ctx.resume();
    if (this._cueNote) { a.synth.noteOff(this._cueNote.ch, this._cueNote.pitch); this._cueNote = null; }
    const c = a.synth.midiChannels?.[cue.part.ch];
    if (c) c.setSystemParameter("gain", Math.max(0.9, this.gainOf(cue.part)));
    a.synth.programChange(cue.part.ch, this._programOf(cue.part));
    a.synth.noteOn(cue.part.ch, cue.pitch, 105);
    this._cueNote = { ch: cue.part.ch, pitch: cue.pitch };
    const name = midiName(cue.pitch);
    this.lastCue = { part: cue.part.name, pitch: cue.pitch, name };
    this._toast(`${cue.part.name} · ${name}`);
    clearTimeout(this._cueT);
    this._cueT = setTimeout(() => {
      if (this._cueNote) { a.synth.noteOff(this._cueNote.ch, this._cueNote.pitch); this._cueNote = null; }
      this.applyMix();
    }, 850);
  }
  _targetMidiAt(q) {
    const p = this.parts.find((x) => x.name === this.myPart) || this.parts[0];
    if (!p || !p.notes.length) return null;
    const tick = q * this.ppq;
    const tr = this.transpose || 0;
    let active = null, next = null, earliest = p.notes[0];
    for (const n of p.notes) {
      if (n.t0 < earliest.t0) earliest = n;
      if (n.t0 <= tick + 2 && n.t1 > tick && (!active || n.pitch > active.pitch)) active = n;
      if (n.t0 >= tick && (!next || n.t0 < next.t0)) next = n;
    }
    const pick = active || next || earliest;
    return pick ? clamp(pick.pitch + tr, 0, 127) : null;
  }
  _onMicStopped() {
    this.micBtn.setAttribute("aria-pressed", "false"); this.micBtn.textContent = "Check pitch";
    this.pitchEl.hidden = true;
    this._sizeBar();
  }
  async toggleMic() {
    if (this.pitchTracker.active || this.pitchTracker.starting) {
      this.pitchTracker.stop();
      return;
    }
    try {
      await this.pitchTracker.start();
      if (!this.pitchTracker.active) return;
      this.micBtn.setAttribute("aria-pressed", "true"); this.micBtn.textContent = "Stop check";
      this.pitchEl.hidden = false;
      this.pitchEl.dataset.state = "idle";
      this.pitchText.textContent = `Listening for ${this.myPart || "your part"}…`;
      if (this._panelIsSheet()) this.toggleMore(false);
      this._sizeBar();
    } catch (e) {
      this._toast("Microphone unavailable: " + e.message);
    }
  }
  feedPitchReading(reading) {
    if (!reading) {
      this.lastPitch = null;
      if (this.pitchTracker.active) {
        this.pitchEl.dataset.state = "idle";
        this.pitchText.textContent = `Listening for ${this.myPart || "your part"}…`;
      }
      return;
    }
    const target = this._targetMidiAt(this.currentQ());
    const cmp = target != null ? comparePitch(reading.midi, target) : null;
    this.lastPitch = { ...reading, target, targetName: target != null ? midiName(target) : null, cmp };
    this.pitchEl.hidden = false;
    this.pitchEl.dataset.state = cmp ? cmp.state : "idle";
    this.pitchText.textContent = cmp
      ? `Singing ${reading.name} · target ${midiName(target)} · ${cmp.label}`
      : `Singing ${reading.name}`;
  }

  // ---------- export & director sharing
  _loudMixFor(partName) {
    const others = this.parts.filter((p) => p.name !== partName && p.kind === "voice");
    const pans = others.length === 1 ? [-0.6] : others.map((_, i) => -0.6 + 1.2 * i / Math.max(1, others.length - 1));
    const map = new Map();
    for (const p of this.parts) {
      if (p.name === partName) map.set(p.name, { gain: 1.0, pan: 0, program: this._programOf(p, partName) });
      else if (p.kind === "piano") map.set(p.name, { gain: 0.22, pan: 0, program: PIANO_PROGRAM });
      else map.set(p.name, { gain: 0.08, pan: pans[others.indexOf(p)] ?? 0, program: this._programOf(p, partName) });
    }
    return map;
  }
  _bakedSmf({ countIn, scale, mixOverride = null }) {
    const ppq = this.ppq, cin = countIn ? this._countInTicks() : 0, tr = this.transpose || 0;
    const ch = this.parts.map((p) => {
      const ov = mixOverride?.get(p.name);
      const gain = ov ? ov.gain : this.gainOf(p), pan = ov ? ov.pan : p.pan, program = ov ? ov.program : this._programOf(p);
      return { ch: p.ch, program,
        volume: clamp(Math.round(100 * Math.sqrt(gain)), 0, 127), pan: clamp(Math.round(64 + pan * 63), 0, 127),
        notes: p.notes.map((n) => ({ t0: n.t0 + cin, t1: n.t1 + cin, pitch: clamp(n.pitch + tr, 0, 127), vel: n.vel })) };
    });
    const clicks = [];
    if (cin) {
      const { count, unit } = this.meter, compound = unit === 8 && count % 3 === 0 && count > 3;
      const n = compound ? count / 3 : count, beat = (compound ? 1.5 : 4 / unit) * ppq;
      for (let i = 0; i < n; i++) clicks.push({ t0: Math.round(i * beat), t1: Math.round(i * beat + ppq / 8), pitch: i === 0 ? CLICK_HI : CLICK_LO, vel: i === 0 ? 120 : 90 });
    }
    if (this.metronome) clicks.push(...this._beatNotes(cin));
    if (clicks.length) ch.push({ ch: CLICK_CH, program: CLICK_PROGRAM, volume: 110, pan: 64, notes: clicks });
    const tempos = this.tempoMap.map((t) => ({ tick: t.tick === 0 ? 0 : t.tick + cin, bpm: t.bpm * scale }));
    return writeSmf({ ppq, tempos, timesig: { num: this.meter.count, den: this.meter.unit }, channels: ch, loop: null,
      endTick: Math.round(this.totalQ * ppq) + cin + ppq * 2, bakeMix: true });
  }
  _countInTicks() { const { count, unit } = this.meter, compound = unit === 8 && count % 3 === 0 && count > 3; return Math.round((compound ? count / 3 * 1.5 : count * 4 / unit) * this.ppq); }
  secOfTickScaled(t, scale) { return this.secOfTick(t) / scale; }

  // Renders the whole score offline with the current balance; returns an AudioBuffer.
  async renderAudio(opts = {}) {
    const a = await this.audio.init(), E = a.E;
    const needsInst = this.parts.some((p) => !CORE_PROGRAMS.has(opts.mixOverride?.get(p.name)?.program ?? this._programOf(p)));
    if (needsInst) await a.ensureInstruments();
    const smf = this._bakedSmf({ countIn: opts.countIn ?? this.countIn, scale: opts.scale ?? this.scale, mixOverride: opts.mixOverride || null });
    const midi = E.BasicMIDI.fromArrayBuffer(smf);
    const cin = (opts.countIn ?? this.countIn) ? this._countInTicks() : 0, scale = opts.scale ?? this.scale;
    const endTick = Math.round(this.totalQ * this.ppq) + cin + this.ppq * 2;
    const tm = this.tempoMap.map((t) => ({ tick: t.tick === 0 ? 0 : t.tick + cin, bpm: t.bpm * scale }));
    let sec = 0, tick = 0, bpm = tm[0].bpm;
    for (const m of tm.slice(1)) { sec += (m.tick - tick) * 60 / (bpm * this.ppq); tick = m.tick; bpm = m.bpm; }
    sec += (endTick - tick) * 60 / (bpm * this.ppq);
    const ctx = new OfflineAudioContext(2, Math.ceil((sec + 2) * EXPORT_RATE), EXPORT_RATE);
    await loadWorklet(ctx);
    const synth = new E.WorkletSynthesizer(ctx);
    synth.connect(ctx.destination);
    await synth.startOfflineRender({ midiSequence: midi, loopCount: 0, soundBankList: a.soundBankList() });
    return ctx.startRendering();
  }
  async _encodeMp3Bytes(buf, onProgress = null) {
    const { Mp3Encoder } = this.audio.E, enc = new Mp3Encoder(2, buf.sampleRate, 128);
    const L = buf.getChannelData(0), R = buf.getChannelData(1), to16 = (f) => { const o = new Int16Array(f.length); for (let i = 0; i < f.length; i++) o[i] = clamp(Math.round(f[i] * 32767), -32768, 32767); return o; };
    const chunks = []; const step = 1152 * 40;
    for (let i = 0; i < L.length; i += step) {
      const l = to16(L.subarray(i, i + step)), r = to16(R.subarray(i, i + step));
      for (let j = 0; j < l.length; j += 1152) { const c = enc.encodeBuffer(l.subarray(j, j + 1152), r.subarray(j, j + 1152)); if (c.length) chunks.push(c); }
      if (onProgress) onProgress(i / L.length);
      await sleep(0);
    }
    const tail = enc.flush(); if (tail.length) chunks.push(tail);
    const total = chunks.reduce((s, c) => s + c.length, 0);
    const out = new Uint8Array(total);
    let off = 0;
    for (const c of chunks) { out.set(c, off); off += c.length; }
    return out;
  }
  async exportMp3() {
    const btn = this.dlMp3; btn.disabled = true; this.prog.hidden = false; this.prog.value = 0;
    this._exportStatus("info", "Rendering MP3…");
    try {
      const buf = await this.renderAudio();
      const bytes = await this._encodeMp3Bytes(buf, (f) => { this.prog.value = f; });
      const L = buf.getChannelData(0);
      const blob = new Blob([bytes], { type: "audio/mpeg" });
      this._download(blob, this._fileName("mp3"));
      this.lastExport = { bytes: blob.size, seconds: buf.length / buf.sampleRate, rmsPeak: Math.max(...[...Array(20)].map((_, k) => { let s = 0; const o = Math.floor(buf.length * k / 20); for (let i = 0; i < 4096; i++) s += L[o + i] ** 2; return Math.sqrt(s / 4096); })) };
      this._exportStatus("ok", "MP3 saved");
    } catch (e) { console.error(e); this._exportStatus("error", "MP3 export failed: " + e.message); }
    finally { btn.disabled = false; this.prog.hidden = true; }
  }
  async exportAllPartsZip() {
    const voices = this.parts.filter((p) => p.kind === "voice");
    if (!voices.length) return;
    const btn = this.dlZip; btn.disabled = true; this.dlMp3.disabled = true; this.prog.hidden = false; this.prog.value = 0;
    try {
      const entries = [];
      for (let i = 0; i < voices.length; i++) {
        const v = voices[i];
        this._exportStatus("info", `${v.name} ${i + 1}/${voices.length}…`);
        const buf = await this.renderAudio({ mixOverride: this._loudMixFor(v.name) });
        const mp3 = await this._encodeMp3Bytes(buf, (f) => { this.prog.value = (i + f) / voices.length; });
        const safe = v.name.replace(/[^A-Za-z0-9._+-]+/g, "_").slice(0, 64) || `part_${i + 1}`;
        entries.push({ name: `${i + 1}_${safe}_louder.mp3`, data: mp3 });
      }
      const rawScore = this.workXml();
      if (typeof rawScore === "string") entries.push({ name: "score.musicxml", data: new TextEncoder().encode(rawScore) });
      else if (rawScore instanceof ArrayBuffer) entries.push({ name: "score.mxl", data: new Uint8Array(rawScore) });
      const zip = makeZip(entries);
      this._download(zip, "rehearsal-parts.zip");
      this.lastZip = { files: entries.map((e) => e.name), bytes: zip.size };
      this._exportStatus("ok", `${voices.length} parts saved`);
    } catch (e) { console.error(e); this._exportStatus("error", "ZIP export failed: " + e.message); }
    finally { btn.disabled = false; this.dlMp3.disabled = false; this.prog.hidden = true; }
  }
  // the score (with the fixes) as a #score= fragment: null when it cannot be one (.mxl, an old browser, too large)
  async _scoreHash() {
    const xml = this.workXml();
    if (typeof xml !== "string" || typeof CompressionStream === "undefined") return null;
    const stream = new Response(new TextEncoder().encode(xml)).body.pipeThrough(new CompressionStream("deflate-raw"));
    const buf = new Uint8Array(await new Response(stream).arrayBuffer());
    let bin = ""; for (let i = 0; i < buf.length; i++) bin += String.fromCharCode(buf[i]);
    const b64 = btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
    this._hashOf = { xml, h: b64.length > 32000 ? null : "score=" + b64 };
    return this._hashOf.h;
  }
  // no query string: the address of a private Space carries its access token (?__sign=)
  _linkFor(h) { return (this.lastShareUrl = location.origin + location.pathname + "#" + h); }
  async _shareUrl() {
    const xml = this.workXml(); if (!xml) return null;
    if (typeof xml !== "string") { this._toast("Sharing requires uncompressed MusicXML."); return null; }
    if (typeof CompressionStream === "undefined") { this._toast("This browser cannot share scores."); return null; }
    try {
      const h = await this._scoreHash();
      if (!h) { this._toast("Score too large to share."); return null; }
      return this._linkFor(h);
    } catch (e) { this._toast("Could not build share link: " + e.message); return null; }
  }
  async copyShareLink(url) {
    url ||= await this._shareUrl(); if (!url) return;
    try { await navigator.clipboard.writeText(url); this._toast("Link copied"); }
    catch (e) { window.prompt("Copy this practice link:", url); }   // no clipboard (a page inside a frame, as on a Space): copy it by hand
  }
  // the link is made before the tap when it can be, so the share sheet opens within the tap (Safari refuses it later)
  async share() {
    const xml = this.workXml(), h = this._hashOf?.xml === xml ? this._hashOf.h : null;
    const url = h ? this._linkFor(h) : await this._shareUrl(); if (!url) return;
    if (navigator.share && matchMedia("(pointer: coarse)").matches) {
      try { await navigator.share({ title: "Practice link", url }); return; } catch (e) { if (e.name === "AbortError") return; }
    }
    return this.copyShareLink(url);
  }
  // the app's own address keeps the score, so that a reload or a bookmark opens it again (a fragment is never sent to a server;
  // the parent page of a Space is not told, which would put the score in huggingface.co's address bar)
  _syncUrl() {
    clearTimeout(this._urlT);
    this._urlT = setTimeout(async () => {
      try {
        const h = await this._scoreHash();
        if (!h) { if (/^#score=/.test(location.hash)) history.replaceState(history.state, "", location.pathname + location.search); return; }
        if (location.hash !== "#" + h) history.replaceState(history.state, "", location.pathname + location.search + "#" + h);
      } catch (e) { /* the score stays playable; only the address is not updated */ }
    }, 900);
  }
  async _loadFromHash() {
    const m = (location.hash || "").match(/#score=([A-Za-z0-9_-]+)/);
    if (!m || typeof DecompressionStream === "undefined") return;
    if (m[1].length > MAX_HASH_B64) { this.setStatus("error", "Shared score link is too large to open."); return; }
    try {
      const padded = m[1].replace(/-/g, "+").replace(/_/g, "/") + "=".repeat((4 - (m[1].length % 4)) % 4);
      const bin = atob(padded);
      const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
      const reader = new Response(bytes).body.pipeThrough(new DecompressionStream("deflate-raw")).getReader();
      const chunks = [];
      let total = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        total += value.byteLength;
        if (total > MAX_HASH_XML_BYTES) {
          await reader.cancel();
          this.setStatus("error", "Shared score exceeds the maximum safe size.");
          return;
        }
        chunks.push(value);
      }
      const out = new Uint8Array(total);
      let off = 0;
      for (const c of chunks) { out.set(c, off); off += c.byteLength; }
      const xml = new TextDecoder().decode(out);
      const doc = new DOMParser().parseFromString(xml, "application/xml");
      if (doc.documentElement?.localName !== "score-partwise" || doc.querySelector("parsererror")) {
        this.setStatus("error", "Shared link does not contain a valid MusicXML score.");
        return;
      }
      this.update(xml, "Score opened from this link.");
    } catch (e) { console.error("hash score decode failed:", e); }
  }
  exportMidi() {
    const smf = this._bakedSmf({ countIn: this.countIn, scale: this.scale });
    this._download(new Blob([smf], { type: "audio/midi" }), this._fileName("mid"));
  }
  exportXml() { this._download(new Blob([this.workXml()], { type: "application/vnd.recordare.musicxml+xml" }), "score.musicxml"); }
  _fileName(ext) {
    const solos = this.parts.filter((p) => p.solo).map((p) => p.name);
    const tag = this.root.dataset.preset ? "-" + this.root.dataset.preset + (this.root.dataset.preset === "equal" ? "" : "-" + this.myPart) : solos.length ? "-solo-" + solos.join("+") : "";
    const tr = this.transpose ? (this.transpose > 0 ? `-up${this.transpose}` : `-dn${-this.transpose}`) : "";
    return `score${tag}${tr}.${ext}`.replace(/[^A-Za-z0-9._+-]+/g, "_");
  }
  _download(blob, name) {
    const a = el("a", { href: URL.createObjectURL(blob), download: name }); document.body.append(a); a.click(); a.remove();
    this.lastDownload = { name, size: blob.size }; setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  }

  // ---------- test / debug hook (read only)
  debug() {
    return { view: this.view || null, more: this.root.classList.contains("sp-more-open"), playing: this.playing, counting: this.counting, q: this.currentQ(), bar: this.barAt(this.currentQ()), bars: this.measures.length, scale: this.scale, transpose: this.transpose, soundMode: this.soundMode, metronome: this.metronome, micOn: this.pitchTracker.active, loop: { ...this.loop },
      parts: this.parts.map((p) => ({ name: p.name, kind: p.kind, ch: p.ch, clef: p.clef || "", hasLyrics: !!p.hasLyrics, defaultProgram: p.defaultProgram, program: this._programOf(p), vol: p.vol, solo: p.solo, mute: p.mute, gain: this.gainOf(p), pan: p.pan, notes: p.notes.length })),
      click: { ch: CLICK_CH, program: CLICK_PROGRAM, hi: CLICK_HI, lo: CLICK_LO, liveProgram: this.audio.synth?.midiChannels?.[CLICK_CH]?.patch?.program ?? null, liveDrum: Boolean(this.audio.synth?.midiChannels?.[CLICK_CH]?.patch?.isGMGSDrum) },
      rms: this.audio.rms(), time: this.audio.seq?.currentTime ?? null, assumed: this.assumed, qbpm: this.tempoMap?.[0]?.bpm, ctxState: this.audio.ctx?.state,
      onNotes: this.lastOn.length, scrolls: this.scrolls || 0, engrave: this.engrave || null, doubtBoxes: this.wrap.querySelectorAll(".sp-doubtbox").length, barH: this.barH || 0, sheet: this.sheet ? { bar: this.sheet.bar, sel: this.sheet.sel } : null, ops: this.ops.length, flagged: this._flagged().map((x) => x.bar), checked: [...this.checked], lastFix: this.lastFix || null, sources: { bars: this.sources.bars.length, matched: this.sources.bars.filter((b) => !b.unmatched).length }, lastExport: this.lastExport || null, lastDownload: this.lastDownload || null, lastCue: this.lastCue, lastPitch: this.lastPitch, lastShareUrl: this.lastShareUrl, lastZip: this.lastZip };
  }
}

// ------------------------------------------------------------------ mounting
export function mount(root, opts) {
  if (root.__scorePlayer) return root.__scorePlayer;
  const p = new ScorePlayer(root, opts); root.__scorePlayer = p; window.scorePlayer = p; return p;
}
window.ScorePlayerModule = { mount, ScorePlayer, detectPitch, comparePitch };
