// Minimal Standard MIDI File reader/writer for the score player (format 1, PPQ division).
// Reader: only what Verovio writes (notes, tempo, time signature, track names, program/controller changes are ignored).
// Writer: one track per channel plus a conductor track; loop markers are "loopstart"/"loopend" markers (spessasynth reads them).

export function readSmf(buf) {
  const d = new DataView(buf instanceof ArrayBuffer ? buf : buf.buffer);
  let p = 0;
  const u32 = () => { const v = d.getUint32(p); p += 4; return v; };
  const u16 = () => { const v = d.getUint16(p); p += 2; return v; };
  const tag = () => { const s = String.fromCharCode(d.getUint8(p), d.getUint8(p + 1), d.getUint8(p + 2), d.getUint8(p + 3)); p += 4; return s; };
  if (tag() !== "MThd") throw new Error("not a MIDI file");
  u32(); u16();
  const ntracks = u16(); const ppq = u16();
  if (ppq & 0x8000) throw new Error("SMPTE time division is not supported");
  const out = { ppq, tracks: [], tempos: [], timesigs: [] };
  for (let t = 0; t < ntracks; t++) {
    if (tag() !== "MTrk") throw new Error("bad track chunk");
    const len = u32(); const end = p + len;
    let tick = 0, status = 0, name = ""; const open = new Map(); const notes = [];
    const vlq = () => { let v = 0, b; do { b = d.getUint8(p++); v = (v << 7) | (b & 0x7f); } while (b & 0x80); return v; };
    while (p < end) {
      tick += vlq();
      let b = d.getUint8(p);
      if (b === 0xff) {
        p++; const type = d.getUint8(p++); const l = vlq();
        if (type === 0x03) name = new TextDecoder().decode(new Uint8Array(d.buffer, d.byteOffset + p, l));
        else if (type === 0x51) out.tempos.push({ tick, usPerQ: (d.getUint8(p) << 16) | (d.getUint8(p + 1) << 8) | d.getUint8(p + 2) });
        else if (type === 0x58) out.timesigs.push({ tick, num: d.getUint8(p), den: 2 ** d.getUint8(p + 1) });
        p += l; continue;
      }
      if (b === 0xf0 || b === 0xf7) { p++; p += vlq(); continue; }
      if (b & 0x80) { status = b; p++; }
      const kind = status & 0xf0, ch = status & 0x0f;
      if (kind === 0xc0 || kind === 0xd0) { p += 1; continue; }
      const a = d.getUint8(p++), c = d.getUint8(p++);
      if (kind === 0x90 && c > 0) { open.set(ch * 128 + a, { tick, vel: c }); }
      else if (kind === 0x80 || (kind === 0x90 && c === 0)) {
        const k = ch * 128 + a, o = open.get(k);
        if (o) { notes.push({ t0: o.tick, t1: tick, pitch: a, vel: o.vel, ch }); open.delete(k); }
      }
    }
    p = end;
    out.tracks.push({ name, notes });
  }
  out.tempos.sort((x, y) => x.tick - y.tick);
  return out;
}

function vlq(n) { const b = [n & 0x7f]; while ((n >>= 7)) b.unshift((n & 0x7f) | 0x80); return b; }
const str = (s) => Array.from(new TextEncoder().encode(s));

// events: [{tick, bytes:[...]}] per track
function trackBytes(events) {
  events.sort((a, b) => a.tick - b.tick || (a.order || 0) - (b.order || 0));
  const body = []; let last = 0;
  for (const e of events) { body.push(...vlq(e.tick - last), ...e.bytes); last = e.tick; }
  body.push(...vlq(0), 0xff, 0x2f, 0x00);
  return [0x4d, 0x54, 0x72, 0x6b, (body.length >>> 24) & 255, (body.length >>> 16) & 255, (body.length >>> 8) & 255, body.length & 255, ...body];
}

// spec: {ppq, tempos:[{tick, bpm}], timesig:{num,den}, channels:[{ch, program, volume(0-127), pan(0-127), notes:[{t0,t1,pitch,vel}]}],
//        loop:{start,end}|null, endTick, bakeMix: write CC7/CC10 (export only)}
export function writeSmf(spec) {
  const tracks = [];
  const cond = [];
  for (const t of spec.tempos) { const us = Math.round(60e6 / t.bpm); cond.push({ tick: t.tick, order: 0, bytes: [0xff, 0x51, 3, (us >> 16) & 255, (us >> 8) & 255, us & 255] }); }
  if (spec.timesig) cond.push({ tick: 0, order: 0, bytes: [0xff, 0x58, 4, spec.timesig.num, Math.log2(spec.timesig.den), 24, 8] });
  if (spec.loop) {
    cond.push({ tick: spec.loop.start, order: 1, bytes: [0xff, 0x06, ...vlq(9), ...str("loopstart")] });
    cond.push({ tick: spec.loop.end, order: 1, bytes: [0xff, 0x06, ...vlq(7), ...str("loopend")] });
  }
  cond.push({ tick: spec.endTick, order: 9, bytes: [0xff, 0x06, ...vlq(3), ...str("end")] });
  tracks.push(trackBytes(cond));
  for (const c of spec.channels) {
    // Live playback must not carry volume/pan events: a loop wrap replays them and would undo the mixer.
    const ev = [{ tick: 0, order: 0, bytes: [0xc0 | c.ch, c.program] }];
    if (spec.bakeMix) ev.push({ tick: 0, order: 0, bytes: [0xb0 | c.ch, 7, c.volume] }, { tick: 0, order: 0, bytes: [0xb0 | c.ch, 10, c.pan] });
    for (const n of c.notes) {
      ev.push({ tick: n.t0, order: 3, bytes: [0x90 | c.ch, n.pitch, n.vel] });
      ev.push({ tick: Math.max(n.t1, n.t0 + 1), order: 2, bytes: [0x80 | c.ch, n.pitch, 0] });
    }
    tracks.push(trackBytes(ev));
  }
  const head = [0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 1, (tracks.length >> 8) & 255, tracks.length & 255, (spec.ppq >> 8) & 255, spec.ppq & 255];
  return new Uint8Array([...head, ...tracks.flat()]).buffer;
}
