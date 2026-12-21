// Client-side singing pitch tracker (YIN cumulative mean normalized difference, pure WebAudio).
const NOTE_NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];

export function midiName(m) {
  const r = Math.round(m);
  return NOTE_NAMES[((r % 12) + 12) % 12] + (Math.floor(r / 12) - 1);
}

export function hzToMidi(hz) {
  return 69 + 12 * Math.log2(hz / 440);
}

export function detectPitch(buf, sampleRate, { minHz = 75, maxHz = 1100, rmsMin = 0.015, threshold = 0.15 } = {}) {
  let sq = 0;
  for (let i = 0; i < buf.length; i++) sq += buf[i] * buf[i];
  const rms = Math.sqrt(sq / buf.length);
  if (rms < rmsMin) return null;
  const half = Math.floor(buf.length / 2);
  const minTau = Math.max(2, Math.floor(sampleRate / maxHz));
  const maxTau = Math.min(half - 2, Math.ceil(sampleRate / minHz));
  if (maxTau <= minTau) return null;

  const cmnd = new Float32Array(maxTau + 1);
  cmnd[0] = 1;
  let running = 0;
  for (let tau = 1; tau <= maxTau; tau++) {
    let diff = 0;
    for (let i = 0; i < half; i++) {
      const d = buf[i] - buf[i + tau];
      diff += d * d;
    }
    running += diff;
    cmnd[tau] = running > 0 ? (diff * tau) / running : 1;
  }

  let bestTau = -1;
  for (let tau = minTau; tau <= maxTau; tau++) {
    if (cmnd[tau] < threshold) {
      while (tau + 1 <= maxTau && cmnd[tau + 1] < cmnd[tau]) tau++;
      bestTau = tau;
      break;
    }
  }
  if (bestTau < 0 || bestTau >= maxTau) return null;

  let refined = bestTau;
  if (bestTau > 0 && bestTau < maxTau) {
    const a = cmnd[bestTau - 1], b = cmnd[bestTau], c = cmnd[bestTau + 1];
    const denom = 2 * (a + c - 2 * b);
    if (b <= a && b <= c && denom > 1e-9) {
      const shift = Math.max(-0.5, Math.min(0.5, (a - c) / denom));
      refined = bestTau + shift;
    }
  }
  const hz = sampleRate / refined;
  if (hz < minHz || hz > maxHz) return null;
  const midi = hzToMidi(hz);
  return { hz, midi, name: midiName(midi), rms, clarity: 1 - cmnd[bestTau] };
}

export function comparePitch(sungMidi, targetMidi) {
  if (sungMidi == null || targetMidi == null) return null;
  const cents = Math.round((sungMidi - targetMidi) * 100);
  const state = Math.abs(cents) <= 30 ? "ok" : cents < 0 ? "flat" : "sharp";
  const label = state === "ok" ? "in tune" : state === "flat" ? `♭ ${Math.abs(cents)}¢ flat` : `♯ ${cents}¢ sharp`;
  return { cents, state, label };
}

export class PitchTracker {
  constructor(onReading, onStop = null) {
    this.onReading = onReading;
    this.onStop = onStop;
    this.active = false;
    this.starting = false;
    this.stream = null;
    this.ctx = null;
    this.analyser = null;
    this.buf = null;
    this.timer = null;
  }

  async start() {
    if (this.active || this.starting) return;
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("microphone is not available in this browser");
    this.starting = true;
    const AC = window.AudioContext || window.webkitAudioContext;
    let ctx = null;
    try {
      ctx = new AC();
      this.ctx = ctx;
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false } });
      if (!this.starting) {
        for (const t of stream.getTracks()) t.stop();
        return;
      }
      this.stream = stream;
      for (const t of stream.getTracks()) t.onended = () => { if (this.active) this.stop(); };
      if (ctx.state === "suspended") await ctx.resume();
      const src = ctx.createMediaStreamSource(stream);
      this.analyser = ctx.createAnalyser();
      this.analyser.fftSize = 2048;
      src.connect(this.analyser);
      this.buf = new Float32Array(this.analyser.fftSize);
      this.active = true;
      this.starting = false;
      this.timer = setInterval(() => {
        if (!this.active || !this.analyser || !this.ctx) return;
        this.analyser.getFloatTimeDomainData(this.buf);
        this.onReading(detectPitch(this.buf, this.ctx.sampleRate));
      }, 60);
    } catch (e) {
      this.starting = false;
      this.stop();
      throw e;
    }
  }

  stop() {
    const wasActive = this.active || this.starting;
    this.active = false;
    this.starting = false;
    if (this.timer) { clearInterval(this.timer); this.timer = null; }
    if (this.stream) {
      for (const t of this.stream.getTracks()) { t.onended = null; t.stop(); }
      this.stream = null;
    }
    if (this.ctx) { this.ctx.close().catch(() => {}); this.ctx = null; }
    this.analyser = null;
    this.onReading(null);
    if (wasActive && this.onStop) this.onStop();
  }
}
