// Score player: renders MusicXML with Verovio, plays it with a SoundFont synthesiser in the browser (spessasynth),
// follows playback with a cursor, and exports MP3 client-side.  Nothing here calls the server: tempo, part balance,
// solo/mute and loops change the running synthesiser; the server's only job is to produce the MusicXML.
//
// Licences: Verovio LGPL-3.0, spessasynth Apache-2.0, lamejs LGPL-3.0, FluidR3_GM soundfont MIT (see vendor/LICENSES.md).
import { readSmf, writeSmf } from "./smf.js";
import * as Edit from "./edit.js";
import { makeZip } from "./zip.js";
import { PitchTracker, comparePitch, detectPitch, midiName } from "./pitch.js";

const BASE = new URL(".", import.meta.url).href;
const SF_URL = BASE + "vendor/choir-piano.sf3";
const PROCESSOR_URL = BASE + "vendor/spessasynth_processor.min.js";
const VOICE_PROGRAM = 53, PIANO_PROGRAM = 0, CLICK_PROGRAM = 115, CLICK_CH = 15;
const PIANO_NAME = /piano|klavier|keyboard|organ|orgel|accomp|pianoforte|clavier|cembalo|harp/i;
const VOICE_NAME = /voice|soprano|alto|tenor|bass|sopran|alt\b|chor|choir|stimme|descant/i;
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
  play: svg('<path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.5-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5z"/>'),
  pause: svg('<rect x="6.5" y="5" width="4" height="14" rx="1.2"/><rect x="13.5" y="5" width="4" height="14" rx="1.2"/>'),
  minus: svg('<path d="M6 12h12"/>', false),
  plus: svg('<path d="M12 6v12M6 12h12"/>', false),
  note: svg('<path d="M9 17.5V6.8l10-2.3v10.6"/><circle cx="6.5" cy="17.5" r="2.5"/><circle cx="16.5" cy="15.1" r="2.5"/>', false),
  sliders: svg('<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>', false),
  close: svg('<path d="M6 6l12 12M18 6L6 18"/>', false),
  score: svg('<path d="M7 4.5v15M7 5h13M7 8h13M7 11h13M7 13h13M7 16h13M7 19h13" stroke-width="1.5"/><path d="M4.8 4.5c-1 .4-1.3 1.3-1.3 2.5v2.6c0 1.2-.4 2-1.4 2.4 1 .4 1.4 1.2 1.4 2.4V17c0 1.2.3 2.1 1.3 2.5" stroke-width="1.5"/>', false),
  link: svg('<path d="M10 14a4 4 0 0 0 5.66 0l3-3a4 4 0 0 0-5.66-5.66l-1 1"/><path d="M14 10a4 4 0 0 0-5.66 0l-3 3a4 4 0 0 0 5.66 5.66l1-1"/>', false),
  flag: svg('<path d="M12 3.5 2.8 19.5h18.4z"/><path d="M12 10v4.2M12 16.8v.1" stroke="#fff" stroke-width="2" stroke-linecap="round"/>'),
  rewind: svg('<path d="M6 5.5v13"/><path d="M18.5 6.5v11a.8.8 0 0 1-1.25.66l-8.1-5.5a.8.8 0 0 1 0-1.32l8.1-5.5a.8.8 0 0 1 1.25.66z"/>', false),
  fork: svg('<path d="M10 2.5v10a2 2 0 0 0 4 0v-10"/><path d="M12 14.5v4.5"/><circle cx="12" cy="20.6" r="1.6" fill="currentColor" stroke="none"/>', false),
  mixer: svg('<path d="M6 4v16M12 4v16M18 4v16"/><path d="M4 15h4M10 8h4M16 12h4" stroke-width="3"/>', false),
  nextflag: svg('<path d="M9 4.5l7.5 7.5-7.5 7.5" stroke="#b86e00" stroke-width="2.6"/>', false),
  piano: svg('<rect x="3.5" y="5" width="17" height="14" rx="1.5"/><path d="M8 5v14M12 5v14M16 5v14"/><path d="M6.6 5v8M10.6 5v8M14.6 5v8" stroke-width="2.6"/>', false),
  speaker: svg('<path d="M4 9.5h3.5L12 5.5v13l-4.5-4H4z"/><path d="M15.5 9a4.2 4.2 0 0 1 0 6M18 6.5a7.6 7.6 0 0 1 0 11"/>', false),
  undo: svg('<path d="M8.5 5.5 4 10l4.5 4.5"/><path d="M4.5 10H14a5.5 5.5 0 0 1 0 11h-3"/>', false),
  check: svg('<path d="M5 12.5l5 5 9.5-10.5"/>', false),
  trash: svg('<path d="M4.5 7h15M9.5 7V4.5h5V7M6.5 7l1 13h9l1-13M10 11v5.5M14 11v5.5"/>', false),
  left: svg('<path d="M14.5 6 8.5 12l6 6"/>', false),
  right: svg('<path d="M9.5 6l6 6-6 6"/>', false),
  up: svg('<path d="M12 19V5.5M6.5 11 12 5.5l5.5 5.5"/>', false),
  down: svg('<path d="M12 5v13.5M6.5 13l5.5 5.5 5.5-5.5"/>', false),
  next: svg('<path d="M5.5 6l6 6-6 6M12.5 6l6 6-6 6"/>', false),
  loop: svg('<path d="M16.5 4l3 3-3 3"/><path d="M4.5 12v-1.5a3.5 3.5 0 0 1 3.5-3.5h11"/><path d="M7.5 20l-3-3 3-3"/><path d="M19.5 12v1.5a3.5 3.5 0 0 1-3.5 3.5H5"/>', false),
  pick: svg('<path d="M9.5 11.5V5a1.5 1.5 0 0 1 3 0v5.5M12.5 10a1.5 1.5 0 0 1 3 0v1M15.5 10.5a1.5 1.5 0 0 1 3 0v4a6 6 0 0 1-6 6h-1a5 5 0 0 1-4.3-2.5L5 14.6a1.4 1.4 0 0 1 2.3-1.6L9.5 15"/>', false),
  mic: svg('<rect x="9" y="3.5" width="6" height="11" rx="3"/><path d="M6 11.5a6 6 0 0 0 12 0M12 17.5v3"/>', false),
  download: svg('<path d="M12 4v11M7.5 10.5 12 15l4.5-4.5M5 19.5h14"/>', false),
  sharp: svg('<rect x="8.6" y="3.8" width="1.7" height="16.8"/><rect x="13.7" y="3.2" width="1.7" height="16.8"/><path d="M5.8 9.6l12.4-3.1v2.7L5.8 12.3zM5.8 15.7l12.4-3.1v2.7L5.8 18.4z"/>'),
  flat: svg('<rect x="7.2" y="3.2" width="2.1" height="17.6"/><path d="M9.3 20.8c3.6-1.8 7.9-4.2 7.9-7.6 0-3-3-4-7.9-.9v2.8c3.1-2 4.8-1.6 4.8.2 0 2-2.3 3.8-4.8 5.2z"/>'),
  gauge: svg('<path d="M4.5 16.5a7.5 7.5 0 1 1 15 0"/><path d="M12 16.5l3.8-4.8"/>', false),
  metronome: svg('<path d="M9 4h6l3.5 16h-13z"/><path d="M12 15.5l4.5-9.5M7 15.5h10"/>', false),
  info: svg('<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5.5M12 7.8v.1"/>', false),
  whole: svg('<path fill-rule="evenodd" d="M6.6 12.5a5.4 3.5 0 1 0 10.8 0a5.4 3.5 0 1 0-10.8 0zM9.8 12.5a2.2 2.9 0 1 0 4.4 0a2.2 2.9 0 1 0-4.4 0z" transform="rotate(-8 12 12.5)"/>'),
  half: svg('<path fill-rule="evenodd" transform="rotate(-22 10 16.5)" d="M5.7 16.5a4.3 3.1 0 1 0 8.6 0a4.3 3.1 0 1 0-8.6 0zM7.1 16.5a2.9 1.45 0 1 0 5.8 0a2.9 1.45 0 1 0-5.8 0z"/><rect x="13.2" y="3.5" width="1.6" height="12.6"/>'),
  quarter: svg('<ellipse cx="10" cy="16.5" rx="4.3" ry="3.1" transform="rotate(-22 10 16.5)"/><rect x="13.2" y="3.5" width="1.6" height="12.6"/>'),
  eighth: svg('<ellipse cx="10" cy="16.5" rx="4.3" ry="3.1" transform="rotate(-22 10 16.5)"/><rect x="13.2" y="3.5" width="1.6" height="12.6"/><path d="M14.8 3.5c.3 3 4.6 3.9 4.6 7.9 0 1.1-.3 2.1-.8 2.9.2-3-1.8-4.4-3.8-5z"/>'),
  sixteenth: svg('<ellipse cx="10" cy="16.5" rx="4.3" ry="3.1" transform="rotate(-22 10 16.5)"/><rect x="13.2" y="3.5" width="1.6" height="12.6"/><path d="M14.8 3.5c.3 2.4 4.4 3.3 4.4 6.4 0 .8-.2 1.5-.5 2.1.1-2.4-1.9-3.5-3.9-3.9z"/><path d="M14.8 7.6c.3 2.4 4.4 3.3 4.4 6.4 0 .8-.2 1.5-.5 2.1.1-2.4-1.9-3.5-3.9-3.9z"/>'),
  dot: svg('<circle cx="12" cy="12.5" r="2.4"/>'),
  rest: svg('<path d="M10.3 3.5l4.3 4.9-3.5 3.7 4.5 5.1"/><path d="M15.6 17.2c-2.3-1.1-4.7-.2-4.3 1.9.2.9.8 1.5 1.5 1.9"/>', false),
  addrest: svg('<path d="M3.5 12h6M6.5 9v6"/><path d="M13.3 3.5l4.3 4.9-3.5 3.7 4.5 5.1"/><path d="M18.6 17.2c-2.3-1.1-4.7-.2-4.3 1.9.2.9.8 1.5 1.5 1.9"/>', false),
};
const LENGTH_ICON = { whole: "whole", half: "half", quarter: "quarter", eighth: "eighth", "16th": "sixteenth" };
const VOICE_SHORT = /^(soprano|sopran|alto|alt|tenor|bass|bass?o|baritone|bariton|mezzo)\b\s*(\d*)/i;
const shortVoice = (name) => { const m = name.match(VOICE_SHORT); if (!m) return null; const w = m[1].toLowerCase();
  return (w.startsWith("bari") ? "Bar" : w.startsWith("mezzo") ? "Mz" : w[0].toUpperCase()) + (m[2] || ""); };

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
  constructor() { this.ready = null; this.ctx = null; this.synth = null; this.seq = null; this.sfBuffer = null; this.E = null; }
  init() {
    if (!this.ready) this.ready = this._init();
    return this.ready;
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
    synth.programChange(CLICK_CH, CLICK_PROGRAM);
    this.ctx = ctx; this.synth = synth;
    this.seq = new E.Sequencer(synth, { skipToFirstNoteOn: false });
    return this;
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
  //  toolbar   my part (chips) · Full score · Hear
  //  main      status, legend, score  |  practice panel (a column on wide screens, a sheet on phones)
  //  dock      progress · back · play · bar · starting note · speed · more
  _build() {
    const r = this.root; r.classList.add("sp"); r.innerHTML = "";
    const icon = (name, cls = "sp-ico") => { const s = el("span", { class: cls, "aria-hidden": "true" }); s.innerHTML = ICON[name]; return s; };
    this.statusEl = el("div", { class: "sp-status", role: "status", "aria-live": "polite" });
    // ---- toolbar
    this.voicesEl = el("div", { class: "sp-voices", role: "radiogroup", "aria-label": "My part" });
    this.fullBtn = el("button", { class: "sp-btn sp-chip sp-full", type: "button", "aria-pressed": "false", "aria-label": "Full score", title: "Full score", onclick: () => this.setView(this.view === "full" ? "part" : "full", true) }, icon("score"), el("span", { class: "sp-full-text" }, "Full score"));
    this.hearEl = el("div", { class: "sp-hear", role: "radiogroup", "aria-label": "Hear" },
      ...HEAR.map(([k, label]) => el("button", { class: "sp-btn sp-seg", type: "button", role: "radio", "aria-checked": String(k === "equal"), "data-preset": k, onclick: () => { this._hearChosen = true; this.preset(k); } }, label)));
    this.hearSel = el("select", { class: "sp-hear-sel", "aria-label": "Hear", onchange: () => { this._hearChosen = true; this.preset(this.hearSel.value); } }, ...HEAR.map(([k, label]) => el("option", { value: k }, label)));
    this.undoChip = el("button", { class: "sp-btn sp-chip sp-undo-chip", type: "button", hidden: true, "aria-label": "Undo the last fix", title: "Undo the last fix", onclick: () => this.undo() }, icon("undo"), el("span", { class: "sp-undo-n" }));
    this.toolbar = el("div", { class: "sp-toolbar", hidden: true }, this.voicesEl, this.fullBtn,
      el("div", { class: "sp-hear-box", title: "Hear" }, icon("speaker", "sp-ico sp-hear-ico"), this.hearEl, this.hearSel), this.undoChip);
    // ---- dock
    this.playBtn = el("button", { class: "sp-btn sp-play", type: "button", "aria-label": "Play", disabled: true, onclick: () => this.toggle() }, icon("play"));
    this.stopBtn = el("button", { class: "sp-btn sp-stop", type: "button", "aria-label": "Back to the start", title: "Back to the start", disabled: true, onclick: () => this.rewind() }, icon("rewind"));
    this.posVal = el("span", { class: "sp-val" }, "–");
    this.posEl = el("span", { class: "sp-stat sp-pos", "aria-label": "Bar" }, this.posVal);
    this.posEl.setAttribute("aria-live", "off");
    this.cueBtn = el("button", { class: "sp-btn sp-cue", type: "button", "aria-label": "Hear starting note", title: "Hear starting note", disabled: true, onclick: () => this.playCue() }, icon("fork"));
    this.tempo = el("input", { type: "range", min: 40, max: 160, step: 5, value: 100, "aria-label": "Speed in percent", oninput: () => this._setTempo(this.tempo.value / 100) });
    this.tempoOut = el("output", { class: "sp-tempo-out" }, "");
    this.tempoPct = el("output", { class: "sp-val sp-tempo-pct", "aria-label": "Speed" }, "1×");
    this.tempoDown = el("button", { class: "sp-btn sp-tempo-step sp-tempo-down", type: "button", "aria-label": "Slower", onclick: () => this._stepTempo(-0.1) }, icon("minus"));
    this.tempoUp = el("button", { class: "sp-btn sp-tempo-step sp-tempo-up", type: "button", "aria-label": "Faster", onclick: () => this._stepTempo(0.1) }, icon("plus"));
    this.moreBtn = el("button", { class: "sp-btn sp-morebtn", type: "button", "aria-label": "Practice options and downloads", "aria-expanded": "false", onclick: () => this.toggleMore() }, icon("sliders"));
    this.progFill = el("span", { class: "sp-prog-fill" });
    this.progLoop = el("span", { class: "sp-prog-loop", hidden: true });
    this.progEl = el("div", { class: "sp-prog", "aria-hidden": "true" }, this.progLoop, this.progFill);
    this.micBtn = el("button", { class: "sp-btn sp-mic", type: "button", "aria-label": "Check my pitch with the microphone", title: "Check my pitch", "aria-pressed": "false", disabled: true, onclick: () => this.toggleMic() }, icon("mic"));
    this.pitchText = el("span", { class: "sp-pitch-text" }, "Sing…");
    this.pitchEl = el("div", { class: "sp-pitch", hidden: true, role: "status", "aria-live": "off" }, this.pitchText,
      el("button", { class: "sp-btn sp-pitch-stop", type: "button", "aria-label": "Stop pitch check", onclick: () => this.pitchTracker.stop() }, icon("close")));
    this.bar = el("div", { class: "sp-bar", hidden: true, role: "group", "aria-label": "Player controls" }, this.progEl, this.pitchEl,
      el("div", { class: "sp-bar-row" }, this.stopBtn, this.playBtn, this.posEl, this.cueBtn,
        el("div", { class: "sp-speed", role: "group", "aria-label": "Speed" }, this.tempoDown, el("span", { class: "sp-stat sp-speed-val" }, this.tempoPct), this.tempoUp), this.moreBtn));
    // ---- practice panel
    const toggle = (cls, label, kids, on, fn) => { const b = el("button", { class: `sp-btn sp-chip sp-toggle ${cls}`, type: "button", "aria-pressed": String(on), "aria-label": label, title: label, onclick: () => fn(b.getAttribute("aria-pressed") !== "true") }, ...kids);
      Object.defineProperty(b, "checked", { get: () => b.getAttribute("aria-pressed") === "true", set: (v) => b.setAttribute("aria-pressed", String(!!v)) }); return b; };
    this.countInEl = toggle("sp-countin", "Count-in", [el("span", {}, "Count-in")], true, (v) => { this.countInEl.checked = v; this.countIn = v; this._save(); });
    this.metroEl = toggle("sp-metro", "Metronome", [icon("metronome")], false, (v) => this._setMetronome(v));
    this.trDown = el("button", { class: "sp-btn sp-tr-down", type: "button", "aria-label": "Transpose down", onclick: () => this.setTranspose(this.transpose - 1) }, icon("minus"));
    this.trUp = el("button", { class: "sp-btn sp-tr-up", type: "button", "aria-label": "Transpose up", onclick: () => this.setTranspose(this.transpose + 1) }, icon("plus"));
    this.trOut = el("output", { class: "sp-tr-out", "aria-label": "Transposition in semitones" }, "±0");
    this.soundSel = el("select", { class: "sp-sound", "aria-label": "Voice sound", onchange: () => this.setSoundMode(this.soundSel.value) },
      el("option", { value: "voice" }, "Choir"), el("option", { value: "my-piano" }, "My part: piano"), el("option", { value: "all-piano" }, "Piano"));
    this.loopOn = toggle("sp-loop-on", "Loop", [icon("loop")], false, (v) => { this.loopOn.checked = v; this._setLoop({ on: v }); });
    this.loopA = el("input", { type: "number", min: 1, value: 1, inputmode: "numeric", "aria-label": "Loop from bar", onchange: () => this._setLoop({ a: +this.loopA.value }, false) });
    this.loopB = el("input", { type: "number", min: 1, value: 1, inputmode: "numeric", "aria-label": "Loop to bar", onchange: () => this._setLoop({ b: +this.loopB.value }, false) });
    this.selectBtn = el("button", { class: "sp-btn sp-select", type: "button", disabled: true, "aria-label": "Choose the loop by tapping bars on the score", title: "Tap bars on the score", "aria-pressed": "false", onclick: () => this._startSelecting() }, icon("pick"));
    this.openEl = el("input", { type: "file", accept: ".musicxml,.xml,.mxl", class: "sp-open-input", "aria-label": "Open a MusicXML file", onchange: () => { const f = this.openEl.files[0]; if (f) this.openFile(f); this.openEl.value = ""; } });
    const row = (cls, ...kids) => el("div", { class: `sp-row ${cls}` }, ...kids);
    this.practiceEl = el("div", { class: "sp-practice" },
      row("sp-loop", this.loopOn, this.loopA, el("span", { class: "sp-to", "aria-hidden": "true" }, "–"), this.loopB, this.selectBtn),
      row("sp-keyrow", el("div", { class: "sp-field sp-transpose", role: "group", "aria-label": "Key", title: "Key" }, el("span", { class: "sp-lead-word", "aria-hidden": "true" }, "Key"), this.trDown, this.trOut, this.trUp)),
      row("sp-timing", this.countInEl, this.metroEl, this.micBtn),
      el("label", { class: "sp-row sp-field sp-tempo", title: "Speed" }, icon("gauge", "sp-ico sp-lead"), el("span", { class: "sp-vh" }, "Speed"), this.tempo, this.tempoOut));
    this.partsEl = el("div", { class: "sp-parts" });
    this.mixEl = el("details", { class: "sp-panel sp-mix" }, el("summary", {}, icon("mixer", "sp-ico sp-lead"), el("span", {}, "Balance")),
      el("label", { class: "sp-row sp-field sp-sound-box", title: "Sound" }, icon("piano", "sp-ico sp-lead"), el("span", { class: "sp-vh" }, "Sound"), this.soundSel), this.partsEl);
    this.dlMp3 = el("button", { class: "sp-btn sp-dl-mp3", type: "button", disabled: true, onclick: () => this.exportMp3() }, "MP3");
    this.dlZip = el("button", { class: "sp-btn sp-dl-zip", type: "button", disabled: true, hidden: true, "aria-label": "Every part as MP3 (ZIP)", title: "Every part as MP3 (ZIP)", onclick: () => this.exportAllPartsZip() }, "Parts");
    this.dlMid = el("button", { class: "sp-btn sp-dl-mid", type: "button", disabled: true, onclick: () => this.exportMidi() }, "MIDI");
    this.dlXml = el("button", { class: "sp-btn sp-dl-xml", type: "button", disabled: true, onclick: () => this.exportXml() }, "MusicXML");
    this.shareBtn = el("button", { class: "sp-btn sp-share", type: "button", disabled: true, onclick: () => this.copyShareLink() }, icon("link"), el("span", {}, "Copy practice link"));
    this.prog = el("progress", { max: 1, value: 0, hidden: true });
    this.exportEl = el("div", { class: "sp-export", role: "group", "aria-label": "Download with the current balance, key, sound and speed" },
      el("div", { class: "sp-row sp-dl" }, icon("download", "sp-ico sp-lead"), this.dlMp3, this.dlMid, this.dlXml, this.dlZip), this.prog);
    this.checksBody = el("div", { class: "sp-checks-body" });
    this.checksEl = el("details", { class: "sp-panel sp-checks", hidden: true }, el("summary", {}, icon("info", "sp-ico sp-lead"), el("span", {}, "Scan details")), this.checksBody);
    this.moreClose = el("button", { class: "sp-btn sp-more-close", type: "button", "aria-label": "Close", onclick: () => this.toggleMore(false) }, icon("close"));
    this.moreEl = el("aside", { class: "sp-more", "aria-label": "Practice options and downloads" },
      this.moreClose,
      el("div", { class: "sp-more-body" }, this.practiceEl, this.mixEl, this.exportEl, this.checksEl));
    this.scrim = el("div", { class: "sp-scrim", hidden: true, onclick: () => this.toggleMore(false) });
    // ---- the score
    this.toastEl = el("div", { class: "sp-toast", role: "status", "aria-live": "polite", hidden: true });
    this.cursor = el("div", { class: "sp-cursor", hidden: true });
    this.scoreEl = el("div", { class: "sp-score" });
    this.noteText = el("span", { class: "sp-note-text" });
    this.noteEl = el("div", { class: "sp-note", role: "status", hidden: true }, this.noteText);   // lives in the bar sheet
    this.wrap = el("div", { class: "sp-scorewrap" }, this.scoreEl, this.cursor);
    this.skeleton = el("div", { class: "sp-skeleton", "aria-hidden": "true" }, ...[0, 1, 2].map(() => el("span", { class: "sp-skel-staff" })));
    this._buildSheet();
    this.mainEl = el("div", { class: "sp-main" }, el("div", { class: "sp-col" }, this.statusEl, this.skeleton, this.wrap), this.moreEl);
    r.append(this.toolbar, this.mainEl, this.scrim, this.sheetEl, this.toastEl, this.bar, this.openEl);
    this.wrap.addEventListener("click", (e) => this._onScoreClick(e));
    this._wireLongPress();
    for (const ev of ["wheel", "touchmove", "keydown"]) addEventListener(ev, () => { this._userScrollAt = performance.now(); }, { passive: true });
    // any other scroll the player did not make itself (a dragged scrollbar, a jump to a link) counts as the singer's too
    document.addEventListener("scroll", (e) => {
      if (e.target !== document && e.target !== document.body) return;
      if (performance.now() - (this._autoScrollAt || -1e9) > 1200) this._userScrollAt = performance.now();
    }, { passive: true, capture: true });
    if (window.ResizeObserver) new ResizeObserver(() => this._sizeBar()).observe(this.bar);
    this._updateTempoOut();
    this.setStatus("idle", 'Choose a photo or PDF and press "Read score".');
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && this.sheet) { this.closeSheet(); return; }
      if (e.key === "Escape" && this.root.classList.contains("sp-more-open")) { this.toggleMore(false); return; }
      if (!this._active || !this.wrap.offsetParent) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && this.ops.length && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName || "")) { e.preventDefault(); this.undo(); return; }
      if (e.code === "Space" && !/INPUT|TEXTAREA|SELECT|BUTTON|SUMMARY/.test(document.activeElement?.tagName || "") && this.hasScore()) { e.preventDefault(); this.toggle(); }
    });
  }
  // the practice panel: a column beside the score on wide screens, a sheet over the score on narrow ones
  _panelIsSheet() { return !matchMedia("(min-width: 1100px)").matches; }
  toggleMore(open = !this.root.classList.contains("sp-more-open")) {
    this.root.classList.toggle("sp-more-open", open);
    this.moreBtn.setAttribute("aria-expanded", String(open));
    this.scrim.hidden = !(open && this._panelIsSheet());
    if (open && this._panelIsSheet()) this.closeSheet();
    if (!this._panelIsSheet() && this.hasScore()) { clearTimeout(this._rz); this._rz = setTimeout(() => this._relayout(), 60); }   // the score's width changed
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
    this.pause(); this.toggleMore(false); this.closeSheet();
    if (this.root.classList.contains("sp-busy")) {
      this._stoppedScan = this._scan; this.root.classList.remove("sp-busy");
      if (this.hasScore()) this.setStatus("info", "Scan stopped. The bars read so far are here.");
      else this.setStatus("idle", 'Choose a photo or PDF and press "Read score".');
    }
    this._activate(false);
  }
  resume() { this._activate(true); }
  scanFailed(msg) {
    if (this._stoppedScan && this._stoppedScan === this._scan) return;    // stopped on purpose
    this.root.classList.remove("sp-busy");
    if (!this.hasScore()) { this._activate(false); this.setStatus("idle", 'Choose a photo or PDF and press "Read score".'); }
    else this.setStatus("error", msg || "The scan did not finish. The last score is still here.");
  }
  _toast(msg, ms = 0) {
    clearTimeout(this._toastT);
    this.toastEl.textContent = msg; this.toastEl.hidden = !msg;
    if (msg && ms) this._toastT = setTimeout(() => { this.toastEl.hidden = true; }, ms);
  }
  _sizeBar() { this.barH = this.bar.hidden ? 0 : Math.ceil(this.bar.getBoundingClientRect().height); this.root.style.setProperty("--sp-barh", this.barH + "px");
    for (const e of [document.documentElement, document.body]) e.style.scrollPaddingBottom = this.barH ? this.barH + 8 + "px" : "";
    document.body.style.paddingBottom = this.barH ? this.barH + 12 + "px" : "";                  // the end of the page stays reachable   // focus and scrollIntoView keep things out from under the bar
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
    this.trOut.textContent = this.transpose === 0 ? "±0" : `${this.transpose > 0 ? "+" : "−"}${Math.abs(this.transpose)}`;
    this.root.dataset.transpose = String(this.transpose);
    if (this.xml && this.audio.synth) return this._enqueue(() => this._reloadForLoop(), "Could not change key: ");
    return Promise.resolve();
  }
  setSoundMode(mode) {
    this.soundMode = ["voice", "my-piano", "all-piano"].includes(mode) ? mode : "voice";
    this.soundSel.value = this.soundMode;
    this._save();
    if (this.xml && this.audio.synth) return this._enqueue(() => this._reloadForLoop(), "Could not change sound: ");
    return Promise.resolve();
  }
  _setMetronome(on) {
    this.metronome = !!on;
    this.metroEl.checked = this.metronome;
    this._save();
    if (this.xml && this.audio.synth) return this._enqueue(() => this._reloadForLoop(), "Could not change metronome: ");
    return Promise.resolve();
  }
  setStatus(kind, msg) { this.statusEl.dataset.kind = kind; this.statusEl.textContent = msg; }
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
    if (!d.xml) { this.root.classList.add("sp-busy"); this.setStatus("info", d.note || ""); return Promise.resolve(); }
    return this.update(d.xml, d.note);
  }
  _scrollToMe() { scroller().scrollTo({ top: 0 }); }
  _scrollTo(e, margin, onlyIfFar = false) {
    const r = e.getBoundingClientRect();
    if (onlyIfFar && r.top >= 0 && r.top < innerHeight * 0.6) return;
    const s = scroller(); s.scrollTo({ top: (s === window ? scrollY : s.scrollTop) + r.top - margin, behavior: "smooth" });
  }
  // a MusicXML (.musicxml/.xml) or compressed (.mxl) file chosen in the browser: it never leaves the machine
  async openFile(file) {
    const buf = await file.arrayBuffer(), zip = new Uint8Array(buf, 0, 2);
    const isZip = zip[0] === 0x50 && zip[1] === 0x4b;
    return this.update(isZip ? buf : new TextDecoder().decode(buf), `${file.name} opened in your browser (not uploaded).`);
  }

  // ---------- loading a score (called for every streamed update)
  update(xml, note) {
    let render = xml;
    if (typeof xml === "string") {   // the server's score becomes the base; the fixes made so far are put on it again
      try {
        const r = this._derive(xml); render = r.render;
        if (r.dropped) note = `${r.dropped === 1 ? "One of your fixes does" : r.dropped + " of your fixes do"} not fit the new reading and was dropped.`;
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
    if (p.xml === this.xml) { this.pending = null; this.setStatus("ok", p.note || ""); this.root.classList.remove("sp-busy"); this._drawDoubts(); return; }
    if (!this.tk || (!this.audio.synth && !this.audioFailed)) return;     // flushed when Verovio and audio settle
    this.pending = null;
    const wasPlaying = this.playing, q = this.posQ;
    if (wasPlaying) this._pauseNow();
    this._loadScore(p.xml);
    this.xml = p.xml;
    this.root.classList.add("sp-hasscore");        // (the score box is not displayed before: it has no size to draw in)
    this.toolbar.hidden = false;
    this._buildParts();                            // (before drawing: the part view shows my part)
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
    else this.setStatus("ok", p.note || "");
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
    for (const c of top ? top.children : []) {
      if (c.tagName === "staffDef") parts.push({ name: label(c), staves: 1 });
      else if (c.tagName === "staffGrp") parts.push({ name: label(c) || label(c.querySelector("staffDef") || c), staves: c.querySelectorAll("staffDef").length });
    }
    const tracks = smf.tracks.filter((t) => t.notes.length);
    const nStaves = parts.reduce((n, p) => n + p.staves, 0);
    if (nStaves !== tracks.length) throw new Error(`cannot match ${nStaves} staves to ${tracks.length} MIDI tracks (a staff has no notes?)`);
    let k = 0;
    parts.forEach((p, i) => {
      p.tracks = tracks.slice(k, k + p.staves); k += p.staves;
      p.name = p.name || (parts.length === 1 ? "Part" : `Part ${i + 1}`);
      p.kind = p.staves >= 2 && !VOICE_NAME.test(p.name) || PIANO_NAME.test(p.name) ? "piano" : "voice";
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
      svgAdditionalAttribute: ["staff@n", "slur@startid", "tie@startid", "fermata@staff", "dir@staff", "dynam@staff", "hairpin@staff", "tempo@staff"] };
    const tier = w < 520 ? "phone" : w < 860 ? "tablet" : "desktop";
    const t = {
      phone:   { scale: 56, lyricSize: 3.6, spacingNonLinear: 0.55, spacingLinear: 0.2, measureMinWidth: 15, lyricWordSpace: 1.6, lyricTopMinMargin: 2.0, lyricHeightFactor: 1.3,
        pageMarginLeft: 20, pageMarginRight: 20, pageMarginTop: 20, pageMarginBottom: 20, spacingSystem: 3, spacingStaff: 4 },
      tablet:  { scale: 52, lyricSize: 3.6, spacingNonLinear: 0.6, spacingLinear: 0.22, measureMinWidth: 18, lyricWordSpace: 1.4, lyricTopMinMargin: 3.0, lyricHeightFactor: 1.3,
        pageMarginLeft: 30, pageMarginRight: 30, pageMarginTop: 30, pageMarginBottom: 30, spacingSystem: 8 },
      desktop: { scale: 48, lyricSize: 3.5, spacingNonLinear: 0.56, spacingLinear: 0.22, measureMinWidth: 15, lyricWordSpace: 1.2, lyricTopMinMargin: 3.0, lyricHeightFactor: 1.3,
        pageMarginLeft: 40, pageMarginRight: 40, pageMarginTop: 30, pageMarginBottom: 30, spacingSystem: 10 },
    }[tier];
    if (view === "full" && tier === "phone") Object.assign(t, { scale: 46, spacingSystem: 2, lyricSize: 3.8 });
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
  // the full score with my part in front: the other staves are drawn lighter
  _myStaves() {
    let n = 0; const out = new Set();
    for (const p of this.parts) { for (let k = 0; k < p.staves; k++) { n++; if (p.name === this.myPart) out.add(String(n)); } }
    return out;
  }
  _spotlight() {
    const mine = this.view === "full" && this.parts.length > 1 ? this._myStaves() : null;
    for (const g of this.scoreEl.querySelectorAll("g.staff[data-n]")) g.classList.toggle("sp-dim", !!mine && !mine.has(g.getAttribute("data-n")));
    for (const g of this.scoreEl.querySelectorAll("g[data-staff]")) g.classList.toggle("sp-dim", !!mine && !g.getAttribute("data-staff").split(/\s+/).some((n) => mine.has(n)));
    for (const g of this.scoreEl.querySelectorAll("g[data-startid]")) {      // slurs and ties: the staff of the note they start on
      const id = g.getAttribute("data-startid").replace(/^#/, ""), st = id && this.scoreEl.querySelector("#" + CSS.escape(id))?.closest("g.staff");
      g.classList.toggle("sp-dim", !!mine && !!st && !mine.has(st.getAttribute("data-n")));
    }
  }
  _markVoices() {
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
      perStaff.get(sys.id).items.push({ t, rects, y: +t.getAttribute("y"), x0: b.x, w: b.width, fs: b.height, shift: 0 });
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
      const gap = (it) => it.rects.length ? 78 + 90 : 0.16 * it.fs;              // room for a hyphen, or a thin space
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
        const it = items[i];
        if (Math.abs(it.shift) < 0.5) continue;
        it.t.setAttribute("x", String(+it.t.getAttribute("x") + it.shift));
        const nxt = items[i + 1], dx = nxt ? (it.shift + nxt.shift) / 2 : it.shift;
        for (const r of it.rects) r.setAttribute("x", String(+r.getAttribute("x") + dx));
        stat.moved++; stat.maxShiftPx = Math.max(stat.maxShiftPx, Math.abs(it.shift) * svgScale(it.t));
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
    const shorts = this.parts.map((p) => shortVoice(p.name)), abbr = shorts.every(Boolean) && new Set(shorts).size === shorts.length;
    this.voicesEl.classList.toggle("sp-abbr", abbr);
    this.voicesEl.replaceChildren(...this.parts.map((p, i) => el("button", { class: "sp-btn sp-chip sp-voice", type: "button", role: "radio", "data-part": p.name, "aria-label": p.name, title: p.name,
      "aria-checked": String(p.name === this.myPart), onclick: () => this.setMyPart(p.name) }, el("span", { class: "sp-vfull", "aria-hidden": "true" }, p.name), ...(abbr ? [el("span", { class: "sp-vshort", "aria-hidden": "true" }, shorts[i])] : []))));
    this.partsEl.innerHTML = "";
    for (const p of this.parts) {
      const vol = el("input", { type: "range", min: 0, max: 100, value: p.vol, "aria-label": `${p.name} volume`, oninput: () => { p.vol = +vol.value; this.applyMix(); } });
      const solo = el("button", { type: "button", class: "sp-btn sp-sm sp-solo", "aria-pressed": p.solo, title: "Solo", onclick: () => { p.solo = !p.solo; this.applyMix(); } }, "S");
      const mute = el("button", { type: "button", class: "sp-btn sp-sm sp-mute", "aria-pressed": p.mute, title: "Mute", onclick: () => { p.mute = !p.mute; this.applyMix(); } }, "M");
      p.ui = { vol, solo, mute };
      this.partsEl.append(el("div", { class: "sp-part", "data-part": p.name }, el("span", { class: "sp-pname" }, p.name), vol, solo, mute));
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
    for (const p of this.parts) {
      if (p.ui) {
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
    this.applyMix();
  }
  _spread(p) { const v = this.parts.filter((x) => x.kind === "voice"); return v.length < 2 ? 0 : -0.35 + 0.7 * v.indexOf(p) / (v.length - 1); }

  // ---------- time bases.  ticks <-> seconds at scale 1 (the sequencer's playbackRate applies the tempo scale)
  secOfTick(t) {
    let s = 0, tick = 0, bpm = this.tempoMap[0].bpm;
    for (const m of this.tempoMap) { if (m.tick >= t) break; s += (m.tick - tick) * 60 / (bpm * this.ppq); tick = m.tick; bpm = m.bpm; }
    return s + (t - tick) * 60 / (bpm * this.ppq);
  }
  tickOfSec(sec) {
    let s = 0, tick = 0, bpm = this.tempoMap[0].bpm;
    for (const m of this.tempoMap) {
      const dt = (m.tick - tick) * 60 / (bpm * this.ppq);
      if (m.tick > 0 && s + dt >= sec) break;
      if (m.tick > 0) { s += dt; tick = m.tick; bpm = m.bpm; }
    }
    return tick + (sec - s) * bpm * this.ppq / 60;
  }
  qbpm() { return this.tempoMap[0].bpm; }
  _updateTempoOut() {
    const b = this.tempoMap ? this.qbpm() * this.scale : null;
    const eq = this.assumed ? "≈" : "=", half = this.meter?.unit === 2;
    this.tempoOut.innerHTML = b ? `<span class="sp-ico sp-beat" aria-hidden="true">${ICON[half ? "half" : "quarter"]}</span> ${eq} ${Math.round(half ? b / 2 : b)}` : "";
    this.tempoOut.setAttribute("aria-label", b ? `${half ? "Half" : "Quarter"} note ${eq} ${Math.round(half ? b / 2 : b)}` : "");
    this.tempoOut.title = this.assumed ? "No tempo marking: assumed" : "";
    this.tempoPct.textContent = `${+this.scale.toFixed(2)}×`;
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
    return VOICE_PROGRAM;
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
        out.push({ t0: t + offsetTick, t1: t + offsetTick + Math.round(this.ppq / 8), pitch: i === 0 ? 76 : 77, vel: i === 0 ? 115 : 80 });
      }
    }
    return out;
  }
  _channels() {
    const tr = this.transpose || 0;
    const ch = this.parts.map((p) => ({
      ch: p.ch, program: this._programOf(p), volume: 100, pan: 64,
      notes: p.notes.map((n) => ({ t0: n.t0, t1: n.t1, pitch: clamp(n.pitch + tr, 0, 127), vel: n.vel }))
    }));
    if (this.metronome) {
      const clicks = this._beatNotes(0);
      if (clicks.length) ch.push({ ch: CLICK_CH, program: CLICK_PROGRAM, volume: 100, pan: 64, notes: clicks });
    }
    return ch;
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
    const endTick = Math.round(this.totalQ * this.ppq) + this.ppq;
    return writeSmf({ ppq: this.ppq, tempos: this.tempoMap.map((t) => ({ tick: t.tick, bpm: t.bpm })), timesig: { num: this.meter.count, den: this.meter.unit },
      channels: this._channels(), loop: this.loop.on ? this._loopTicks() : null, endTick, ...extra });
  }
  async _loadSequence() {
    const a = this.audio; await a.init();
    const v = ++this.seqVersion;
    await a.loadSong(this._smf());
    if (v !== this.seqVersion) return;
    a.seq.loopCount = this.loop.on ? 1e9 : 0;
    a.seq.playbackRate = this.scale;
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
      this.wrap.append(el("div", { class: "sp-loopbox", style: `left:${r.left - w.left}px;top:${r.top - w.top}px;width:${r.width}px;height:${r.height}px` }));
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
    this.wrap.querySelectorAll(".sp-doubtbox").forEach((d) => d.remove());
    this._hideNote();
    const d = this.doubts, n = this.measures.length;
    const flagged = this._flagged(), omitted = (d?.omitted || []).filter((x) => x.bar >= 1 && x.bar <= n);
    this.root.dataset.toCheck = String(flagged.length);    // bars left to check in my part (the tints say where)
    this.root.dataset.omitted = String(omitted.length);
    this.undoChip.hidden = !this.ops.length;
    this.undoChip.lastChild.textContent = this.ops.length > 1 ? String(this.ops.length) : "";
    this.undoChip.setAttribute("aria-label", this.ops.length === 1 ? "Undo the last fix" : `Undo the last fix (${this.ops.length} fixes)`);
    if (!this.measureEls) return;
    const w = this.wrap.getBoundingClientRect();
    const myStaves = this.view === "full" && this.parts.length > 1 ? this._myStaves() : null;
    const boxOf = (g) => {       // the bar, or in the full score the staves of my part in it (with their words)
      const st = myStaves ? [...g.querySelectorAll("g.staff[data-n]")].filter((s) => myStaves.has(s.getAttribute("data-n"))) : [];
      if (!st.length) return g.getBoundingClientRect();
      const rs = st.map((s) => s.getBoundingClientRect()), mr = g.getBoundingClientRect();
      const top = Math.min(...rs.map((r) => r.top)) - 4, bottom = Math.max(...rs.map((r) => r.bottom)) + 4;
      return { left: mr.left, right: mr.right, width: mr.width, top, bottom, height: bottom - top };
    };
    for (const x of flagged) {
      const g = this.measureEls.get(this.measures[x.bar - 1].id); if (!g) continue;
      const r = boxOf(g);
      this.wrap.append(el("div", { class: "sp-doubtbox", "data-bar": x.bar, style: `left:${r.left - w.left}px;top:${r.top - w.top}px;width:${r.width}px;height:${r.height}px` }));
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
    this.selectBtn.setAttribute("aria-pressed", "true");
    this._toast("Tap the first bar");
    this._scrollTo(this.wrap, 56);                      // the controls sit below the score: bring the score up
  }
  _endSelecting(msg) { this.selecting = null; this.root.classList.remove("sp-selecting"); this.selectBtn.setAttribute("aria-pressed", "false"); this._toast(msg, 2500); }
  _barAt(x, y) {   // the bar under a point, by geometry: a click between the staff lines (which hits the svg, not the bar) counts too
    return this.measures.find((m) => { const g = this.measureEls?.get(m.id); if (!g) return false; const r = g.getBoundingClientRect(); return x >= r.left && x <= r.right && y >= r.top && y <= r.bottom; });
  }
  _onScoreClick(e) {
    if (this._lpFired) { this._lpFired = false; return; }      // a long press has already opened the bar
    const m = this._barAt(e.clientX, e.clientY);
    if (!m) return;
    if (this.selecting) {
      if (this.selecting.step === 0) { this.selecting = { step: 1, a: m.n }; this._toast(`${m.n} – tap the last bar`); return; }
      const a = Math.min(this.selecting.a, m.n), b = Math.max(this.selecting.a, m.n);
      this._endSelecting(a === b ? `Loop: bar ${a}` : `Loop: bars ${a}–${b}`);
      this._setLoop({ on: true, a, b }); return;
    }
    if (e.shiftKey && this.loop.a) { this._setLoop({ on: true, b: Math.max(m.n, this.loop.a) }); return; }
    this.seekBar(m.n);
    if (this.sheet || (!this.playing && this._isFlagged(m.n))) this.openSheet(m.n);   // paused, a tinted bar opens its close-up; with the close-up open, a tap moves it
    else if (this.playing && this._isFlagged(m.n)) this._toast("Pause to check this bar", 2000);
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
    this.ops = []; this.opSeq = 0; this.checked = new Set(); this.sources = { bars: [], systems: {}, images: {}, parts: {}, pages: [] }; this.imgs = new Map();
    this.workDoc = null; this.baseXml = null; this.baseDoc = null; this.doubts = null; this.transpose = 0;
    this.checksEl.hidden = true; this.checksBody.replaceChildren(); this.toggleMore(false);
    if (this.trOut) this.trOut.textContent = "±0";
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
    const ib = (cls, label, name, fn) => { const b = btn(cls, label, "", fn); b.innerHTML = `<span class="sp-ico" aria-hidden="true">${ICON[name]}</span>`; return b; };
    this.sheetTitle = el("h3", { class: "sp-sheet-title" });
    this.pitchName = el("span", { class: "sp-pitch-name", "aria-label": "Chosen note" });
    this.fillMark = el("span", { class: "sp-fill-mark", hidden: true });
    this.srcCanvas = el("canvas", { class: "sp-src-canvas" });
    this.srcMsg = el("p", { class: "sp-src-msg" });
    this.srcBox = el("div", { class: "sp-src-box" }, this.srcCanvas);
    this.srcFig = el("figure", { class: "sp-fig sp-src", "aria-label": "Your page" }, this.srcBox, this.srcMsg);
    this.engEl = el("div", { class: "sp-eng-svg" });
    this.engMsg = el("p", { class: "sp-src-msg" });
    this.engFig = el("figure", { class: "sp-fig sp-eng", "aria-label": "What was read" }, this.engEl, this.engMsg);
    this.prevBtn = ib("sp-prev", "Previous note", "left", () => this._moveSel(-1));
    this.nextBtn = ib("sp-next", "Next note", "right", () => this._moveSel(1));
    this.upBtn = ib("sp-up", "Higher", "up", () => this._fixSel((id) => ({ t: "step", id, d: 1 })));
    this.downBtn = ib("sp-down", "Lower", "down", () => this._fixSel((id) => ({ t: "step", id, d: -1 })));
    this.sharpBtn = ib("sp-sharp", "Sharp", "sharp", () => this._fixSel((id) => ({ t: "acc", id, a: 1 })));
    this.flatBtn = ib("sp-flat", "Flat", "flat", () => this._fixSel((id) => ({ t: "acc", id, a: -1 })));
    // note values: the plain value (the dot is kept), and the dot on or off
    this.lenBtns = Edit.LENGTHS.filter((L) => !L.dots).map((L) => { const b = ib("sp-len", L.label, LENGTH_ICON[L.type], () => this._fixSel((id) => ({ t: "len", id, q: this._withDot(L.q, id) })));
      b.dataset.q = L.q; b.setAttribute("aria-pressed", "false"); return b; });
    this.dotBtn = ib("sp-dot", "Dotted", "dot", () => this._fixSel((id) => ({ t: "len", id, q: this._toggledDot(id) })));
    this.dotBtn.setAttribute("aria-pressed", "false");
    this.restBtn = ib("sp-torest", "Make this note a rest", "rest", () => this._fixSel((id) => ({ t: "rest", id })));
    this.addRestBtn = ib("sp-addrest", "Add a rest after this note", "addrest", () => this._fixSel((id) => ({ t: "addrest", id, qs: this._restLengths(), nid: ++this.opSeq * 100 })));
    this.delBtn = ib("sp-del", "Remove this note", "trash", () => this._fixSel((id) => ({ t: "del", id })));
    this.fillEl = el("p", { class: "sp-fill sp-vh", role: "status", "aria-live": "polite" });
    this.sheetUndo = ib("sp-sheet-undo", "Undo the last fix", "undo", () => this.undo());
    this.checkBtn = ib("sp-check-bar", "Mark this bar as checked", "check", () => this.markChecked());
    this.editEl = el("div", { class: "sp-edit" },
      el("div", { class: "sp-edit-row sp-edit-pitch", role: "group", "aria-label": "Pitch" }, this.prevBtn, this.nextBtn, this.upBtn, this.downBtn, this.sharpBtn, this.flatBtn),
      el("div", { class: "sp-edit-row sp-edit-len", role: "group", "aria-label": "Length" }, ...this.lenBtns, this.dotBtn),
      el("div", { class: "sp-edit-row sp-edit-act" }, this.restBtn, this.addRestBtn, this.delBtn, el("span", { class: "sp-cell" }), this.sheetUndo, this.checkBtn), this.fillEl);
    this.whyBtn = ib("sp-why", "Why this bar is tinted", "info", () => { this.noteEl.hidden = !this.noteEl.hidden; this.whyBtn.setAttribute("aria-expanded", String(!this.noteEl.hidden)); });
    this.nextFlagBtn = ib("sp-next-flag", "Next bar to check", "nextflag", () => this._nextFlagged());
    this.closeBtn = ib("sp-sheet-close", "Close", "close", () => this.closeSheet());
    this.playBarBtn = btn("sp-play-bar", "Play this bar", "", () => this.sheet && this._enqueue(() => this._audition(this.sheet.bar), "Could not play the bar: "));
    this.playBarBtn.innerHTML = `<span class="sp-ico" aria-hidden="true">${ICON.play}</span>`;
    this.sheetEl = el("section", { class: "sp-sheet", hidden: true, role: "dialog", "aria-label": "Check a bar" },
      el("div", { class: "sp-sheet-head" }, this.sheetTitle, this.pitchName, this.fillMark, el("span", { class: "sp-gap" }), this.whyBtn, this.playBarBtn, this.nextFlagBtn, this.closeBtn),
      this.noteEl, el("div", { class: "sp-scroll" }, el("div", { class: "sp-compare" }, this.srcFig, this.engFig)), this.editEl);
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
  closeSheet() { if (!this.sheet && this.sheetEl.hidden) return; this.sheet = null; this.sheetEl.hidden = true; this.root.classList.remove("sp-sheeting"); document.body.style.paddingBottom = this.barH ? this.barH + 12 + "px" : ""; }
  _clearOfSheet(n) {   // the tapped bar must stay in view above the sheet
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
    this.sheetTitle.textContent = `Bar ${n}`;
    this.sheetTitle.setAttribute("aria-label", `Bar ${n}` + (this.parts.length > 1 ? `, ${this.myPart}` : ""));
    this.noteText.textContent = say; this.noteEl.hidden = true; this._noteBar = n;
    this.whyBtn.hidden = !(flagged && say); this.whyBtn.setAttribute("aria-expanded", "false");
    this.checkBtn.hidden = !flagged;
    this.nextFlagBtn.style.visibility = this._flagged().some((x) => x.bar !== n) ? "" : "hidden";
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
    this.srcFig.setAttribute("aria-label", crop?.page ? "Your page (the bar was not found on it)" : "Your page");
    const imgP = crop ? this._image(crop.key) : null;
    if (!crop || !imgP) { this.srcCanvas.width = this.srcCanvas.height = 0; this.srcMsg.textContent = "Page not read yet."; return; }
    let img; try { img = await imgP; } catch (e) { this.srcMsg.textContent = "Page picture unavailable."; return; }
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
    if (crop.page) this.srcMsg.textContent = `This is the whole page. Look for bar ${n}.`;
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
    if (ev) { this.sheet.sel = ev.id; this._markSel(); }
  }
  _moveSel(d) {
    const ev = this._events(), i = ev.findIndex((x) => x.ids.includes(this.sheet.sel)), j = clamp(i + d, 0, ev.length - 1);
    if (ev[j]) { this.sheet.sel = ev[j].id; this._markSel(); }
  }
  _markSel() {
    const sh = this.sheet; if (!sh) return;
    this.engEl.querySelectorAll(".sp-sel").forEach((g) => g.classList.remove("sp-sel"));
    this.engEl.querySelectorAll(".sp-selbox").forEach((g) => g.remove());
    const ev = this._events(), at = ev.findIndex((x) => x.ids.includes(sh.sel)), cur = ev[at];
    const g = cur && this.engEl.querySelector("#" + CSS.escape(cur.id));
    if (g) {
      g.classList.add("sp-sel");
      const r = g.getBoundingClientRect(), w = this.engEl.getBoundingClientRect();
      this.engEl.append(el("div", { class: "sp-selbox", style: `left:${r.left - w.left - 6}px;top:${r.top - w.top - 6}px;width:${r.width + 12}px;height:${r.height + 12}px` }));
    }
    const rest = !!cur?.rest, enabled = !!cur;
    for (const b of [this.upBtn, this.downBtn, this.sharpBtn, this.flatBtn]) b.disabled = !enabled || rest;
    for (const b of [...this.lenBtns, this.dotBtn, this.restBtn, this.delBtn, this.addRestBtn]) b.disabled = !enabled;
    this.restBtn.disabled = !enabled || rest;
    this.prevBtn.disabled = at <= 0; this.nextBtn.disabled = at < 0 || at >= ev.length - 1;
    // the length of the chosen note and what the bar holds now
    if (cur) {
      const { note, part, measureIdx } = Edit.find(this.workDoc, cur.id), div = Edit.context(part, measureIdx).divisions, q = Edit.lengthOf(note, div);
      const L = Edit.LENGTHS.find((x) => Math.abs(x.q - q) < 1e-6);
      for (const b of this.lenBtns) b.setAttribute("aria-pressed", String(!!L && Math.abs(+b.dataset.q * (L.dots ? 1.5 : 1) - q) < 1e-6));
      this.dotBtn.setAttribute("aria-pressed", String(!!L?.dots));
      const f = Edit.fill(this.workDoc, cur.id, this.baseDoc);
      this.pitchName.textContent = rest ? "" : Edit.nameOf(note).replace(/^([A-G])#/, "$1♯").replace(/^([A-G])b/, "$1♭");
      this.fillEl.textContent = (sh.msg ? sh.msg + " " : "") + f.text;
      this.fillEl.dataset.ok = String(f.ok); this.fillEl.dataset.diff = String(f.diff);
      this._showFill(f);
    } else { this.fillEl.textContent = sh.msg || ""; this.pitchName.textContent = ""; this.fillMark.hidden = true; }
    this.sheetUndo.disabled = !this.ops.length;
  }
  // a beat mismatch, shown as the missing (−) or extra (+) note values; nothing when the bar adds up
  _showFill(f) {
    const off = !f.ok && Math.abs(f.diff) > 1e-6;
    this.fillMark.hidden = !off; this.root.dataset.fill = off ? (f.diff > 0 ? "short" : "over") : "ok";
    if (!off) return;
    const byQ = new Map(Edit.LENGTHS.map((L) => [L.q, L]));
    const parts = Edit.decompose(Math.abs(f.diff)).map((q) => byQ.get(q)).filter(Boolean);
    this.fillMark.innerHTML = `<span aria-hidden="true">${f.diff > 0 ? "−" : "+"}</span>` + parts.map((L) => `<span class="sp-ico" aria-hidden="true">${ICON[LENGTH_ICON[L.type]]}</span>${L.dots ? '<span class="sp-ico sp-dotted" aria-hidden="true">' + ICON.dot + "</span>" : ""}`).join("");
    this.fillMark.title = f.text; this.fillMark.setAttribute("aria-label", f.text);
  }
  // the length a value button gives the chosen note (its dot kept), and the length with the dot toggled
  _withDot(q, id) {
    const { note, part, measureIdx } = Edit.find(this.workDoc, id), cur = Edit.LENGTHS.find((x) => Math.abs(x.q - Edit.lengthOf(note, Edit.context(part, measureIdx).divisions)) < 1e-6);
    const dotted = Edit.LENGTHS.find((x) => x.dots && Math.abs(x.q - q * 1.5) < 1e-6);
    return cur?.dots && dotted ? dotted.q : q;
  }
  _toggledDot(id) {
    const { note, part, measureIdx } = Edit.find(this.workDoc, id), q = Edit.lengthOf(note, Edit.context(part, measureIdx).divisions);
    const cur = Edit.LENGTHS.find((x) => Math.abs(x.q - q) < 1e-6);
    if (cur?.dots) return q / 1.5;
    const dotted = Edit.LENGTHS.find((x) => x.dots && Math.abs(x.q - q * 1.5) < 1e-6);
    if (!dotted) throw new Edit.EditError("No dotted value for this note.");
    return dotted.q;
  }
  _restLengths() {   // an added rest fills what the bar lacks (in as many rests as the list needs), else one quarter
    const f = this.sheet.sel ? Edit.fill(this.workDoc, this.sheet.sel, this.baseDoc) : null;
    const qs = f && f.diff > 0 ? Edit.decompose(f.diff) : [];
    return qs.length ? qs : [1];
  }

  // ---------- a fix: change the score, engrave it, and play the bar at once
  _fixSel(make) {
    if (!this.sheet?.sel || !this.editable()) return Promise.resolve();
    return this._enqueue(() => {
      let op; try { op = make(this.sheet.sel); } catch (e) { if (e instanceof Edit.EditError) { this._toast(e.message, 2500); return; } throw e; }
      return this._fixNow(op);
    }, "Could not make the fix: ");
  }
  async _fixNow(op) {
    const sh = this.sheet; if (!sh) return;
    const r = Edit.build(this.baseXml, this.ops);
    const before = (() => { try { return Edit.nameOf(Edit.find(r.doc, op.id).note); } catch (e) { return ""; } })();
    let sel;
    try { sel = Edit.apply(r.doc, op); } catch (e) {
      if (e instanceof Edit.EditError) { sh.msg = e.message; this._markSel(); this._toast(e.message, 2500); return; }
      throw e;
    }
    const after = (() => { try { return Edit.nameOf(Edit.find(r.doc, sel || op.id).note); } catch (e) { return ""; } })();
    this.ops = [...this.ops, op]; this.workDoc = r.doc;
    sh.sel = sel;
    sh.msg = { step: `${before} → ${after}.`, acc: `${before} → ${after}.`, len: "Length changed.", rest: "Now a rest.", del: "Note removed.", addrest: "Rest added." }[op.t] || "";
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
      if (this.sheet) { this.sheet.msg = "Undone."; if (gone && gone.nid != null && this.sheet.sel === "spx" + gone.nid) this.sheet.sel = null; }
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
    this._drawDoubts();
    const next = this._flagged().find((x) => x.bar > n) || this._flagged()[0];
    if (next) { this.seekBar(next.bar); this.openSheet(next.bar); this._toast(`Bar ${n} ✓`, 1500); }
    else { this.closeSheet(); this._toast("All bars checked ✓", 2500); }
  }
  _nextFlagged() {
    const n = this.sheet?.bar || 0, f = this._flagged(), next = f.find((x) => x.bar > n) || f[0];
    if (next) { this.seekBar(next.bar); this.openSheet(next.bar); }
  }

  // ---------- transport
  currentQ() {
    const seq = this.audio.seq;
    if (!this.playing || !seq) return this.posQ;
    return this.tickOfSec(seq.currentTime) / this.ppq;
  }
  _seekToQ(q) { this.posQ = q; if (this.audio.seq) this.audio.seq.currentTime = this.secOfTick(q * this.ppq); this._updatePos(); this._moveCursor(true); }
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
    this.playBtn.innerHTML = `<span class="sp-ico" aria-hidden="true">${ICON.pause}</span>`; this.playBtn.setAttribute("aria-label", "Pause"); this.root.classList.add("sp-playing");
    this.cursor.hidden = false;
    let q = this.posQ;
    if (this.loop.on) { const m = this.measures[this.loop.a - 1]; if (q < m.q || q >= this.measures[this.loop.b - 1].qEnd) q = m.q; }
    if (q >= this.totalQ - 0.01) q = 0;
    a.seq.currentTime = this.secOfTick(q * this.ppq);
    if (this.countIn && q <= (this.measures[this.loop.on ? this.loop.a - 1 : 0]?.q ?? 0) + 1e-6) await this._clicks(token);
    if (this._token !== token) return;
    a.seq.playbackRate = this.scale; a.seq.play();
    this._tick();
  }
  async _clicks(token) {
    const { count, unit } = this.meter, compound = unit === 8 && count % 3 === 0 && count > 3;
    const n = compound ? count / 3 : count, beatQ = compound ? 1.5 : 4 / unit;
    const beatMs = beatQ * 60000 / (this.qbpm() * this.scale), s = this.audio.synth, t0 = performance.now();
    this.counting = true; this.root.classList.add("sp-counting");
    for (let i = 0; i < n; i++) {
      const due = t0 + i * beatMs; await sleep(Math.max(0, due - performance.now()));
      if (this._token !== token) { this.counting = false; return; }
      const note = i === 0 ? 76 : 77; s.noteOn(CLICK_CH, note, i === 0 ? 120 : 90); setTimeout(() => s.noteOff(CLICK_CH, note), 120);
      this.posVal.textContent = String(i + 1); this.posEl.firstChild.textContent = "Count-in";
    }
    await sleep(Math.max(0, t0 + n * beatMs - performance.now()));
    this.counting = false; this.root.classList.remove("sp-counting"); this.posEl.firstChild.textContent = "Bar";
  }
  _pauseNow() {
    if (!this.playing) return;
    this.posQ = this.currentQ(); this.playing = false; this._token = null;
    this.audio.seq?.pause(); this.audio.synth?.stopAll();
    this.playBtn.innerHTML = `<span class="sp-ico" aria-hidden="true">${ICON.play}</span>`; this.playBtn.setAttribute("aria-label", "Play"); this.root.classList.remove("sp-playing", "sp-counting");
    this.counting = false; this.posEl.firstChild.textContent = "Bar";
  }
  pause() { this._pauseNow(); this._updatePos(); }
  _tick() {
    if (!this.playing) return;
    const seq = this.audio.seq;
    if (!this.counting) {
      if (this._stopAtQ != null && this.currentQ() >= this._stopAtQ - 0.02) { const q0 = this._auditFrom; this._stopAtQ = null; this._pauseNow(); this._seekToQ(q0 ?? 0); return; }   // a bar played to hear a fix
      if (!this.loop.on && (seq.isFinished || seq.currentTime >= this.secOfTick(this.totalQ * this.ppq) + 0.4)) { this._pauseNow(); this.posQ = 0; this._seekToQ(0); this._moveCursor(true); return; }
      this._moveCursor(false); this._updatePos();
    }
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
    this.posVal.textContent = `${b}\u2009/\u2009${n}`;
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
    const vh = innerHeight, bar = this.barH || 0, top = 12, bottom = vh - bar - 16;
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
    a.synth.noteOn(cue.part.ch, cue.pitch, 105);
    this._cueNote = { ch: cue.part.ch, pitch: cue.pitch };
    const name = midiName(cue.pitch);
    this.lastCue = { part: cue.part.name, pitch: cue.pitch, name };
    this._toast(`${cue.part.name} starting note: ${name}`, 2000);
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
    this.micBtn.setAttribute("aria-pressed", "false"); this.micBtn.setAttribute("aria-label", "Check my pitch with the microphone");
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
      this.micBtn.setAttribute("aria-pressed", "true"); this.micBtn.setAttribute("aria-label", "Stop pitch check");
      this.pitchEl.hidden = false;
      this.pitchEl.dataset.state = "idle";
      this.pitchText.textContent = `Listening for ${this.myPart || "your part"}…`;
      if (this._panelIsSheet()) this.toggleMore(false);
      this._sizeBar();
    } catch (e) {
      this._toast("Microphone unavailable: " + e.message, 3500);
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
      for (let i = 0; i < n; i++) clicks.push({ t0: Math.round(i * beat), t1: Math.round(i * beat + ppq / 8), pitch: i === 0 ? 76 : 77, vel: i === 0 ? 120 : 90 });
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
    await synth.startOfflineRender({ midiSequence: midi, loopCount: 0, soundBankList: [{ bankOffset: 0, soundBankBuffer: a.sfBuffer.slice(0) }] });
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
    this.setStatus("info", "Rendering the MP3 in your browser…");
    try {
      const buf = await this.renderAudio();
      const bytes = await this._encodeMp3Bytes(buf, (f) => { this.prog.value = f; });
      const L = buf.getChannelData(0);
      const blob = new Blob([bytes], { type: "audio/mpeg" });
      this._download(blob, this._fileName("mp3"));
      this.lastExport = { bytes: blob.size, seconds: buf.length / buf.sampleRate, rmsPeak: Math.max(...[...Array(20)].map((_, k) => { let s = 0; const o = Math.floor(buf.length * k / 20); for (let i = 0; i < 4096; i++) s += L[o + i] ** 2; return Math.sqrt(s / 4096); })) };
      this.setStatus("ok", `MP3 ready (${(blob.size / 1e6).toFixed(1)} MB, ${Math.round(buf.length / buf.sampleRate)} s).`); this._toast(this.statusEl.textContent, 3000);
    } catch (e) { console.error(e); this.setStatus("error", "MP3 export failed: " + e.message); }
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
        this.setStatus("info", `Rendering ${v.name} (${i + 1} of ${voices.length})…`);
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
      this.setStatus("ok", `All ${voices.length} parts packed (${(zip.size / 1e6).toFixed(1)} MB ZIP).`); this._toast(this.statusEl.textContent, 3000);
    } catch (e) { console.error(e); this.setStatus("error", "ZIP export failed: " + e.message); }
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
    if (typeof xml !== "string") { this._toast("Share links require uncompressed MusicXML. Download the score file instead.", 4000); return null; }
    if (typeof CompressionStream === "undefined") { this._toast("Share links require a newer browser. Download MusicXML instead.", 3500); return null; }
    try {
      const h = await this._scoreHash();
      if (!h) { this._toast("Score is too large for a URL. Share the MusicXML file instead.", 4000); return null; }
      return this._linkFor(h);
    } catch (e) { this._toast("Could not build share link: " + e.message, 3500); return null; }
  }
  async copyShareLink(url) {
    url ||= await this._shareUrl(); if (!url) return;
    try { await navigator.clipboard.writeText(url); this._toast("Link copied", 2500); }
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
      parts: this.parts.map((p) => ({ name: p.name, kind: p.kind, ch: p.ch, program: this._programOf(p), vol: p.vol, solo: p.solo, mute: p.mute, gain: this.gainOf(p), pan: p.pan, notes: p.notes.length })),
      rms: this.audio.rms(), time: this.audio.seq?.currentTime ?? null, assumed: this.assumed, qbpm: this.tempoMap?.[0]?.bpm, ctxState: this.audio.ctx?.state,
      onNotes: this.lastOn.length, scrolls: this.scrolls || 0, engrave: this.engrave || null, doubtBoxes: this.wrap.querySelectorAll(".sp-doubtbox").length, omitMarks: +(this.root.dataset.omitted || 0), barH: this.barH || 0, sheet: this.sheet ? { bar: this.sheet.bar, sel: this.sheet.sel } : null, ops: this.ops.length, flagged: this._flagged().map((x) => x.bar), checked: [...this.checked], lastFix: this.lastFix || null, sources: { bars: this.sources.bars.length, matched: this.sources.bars.filter((b) => !b.unmatched).length }, lastExport: this.lastExport || null, lastDownload: this.lastDownload || null, lastCue: this.lastCue, lastPitch: this.lastPitch, lastShareUrl: this.lastShareUrl, lastZip: this.lastZip };
  }
}

// ------------------------------------------------------------------ mounting
export function mount(root, opts) {
  if (root.__scorePlayer) return root.__scorePlayer;
  const p = new ScorePlayer(root, opts); root.__scorePlayer = p; window.scorePlayer = p; return p;
}
window.ScorePlayerModule = { mount, ScorePlayer, detectPitch, comparePitch };
