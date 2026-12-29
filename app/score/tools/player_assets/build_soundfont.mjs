import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { SoundBankLoader } from "spessasynth_core";
const SRC = process.argv[2], OUT = process.argv[3], Q = process.argv[4] || "5", BANK = process.argv[5] || "core";
const buf = fs.readFileSync(SRC);
const bank = SoundBankLoader.fromArrayBuffer(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
// core: Acoustic Grand (0), Voice Oohs (53), Woodblock (115), + Standard drum Hi/Lo Woodblock (keys 76-77).
// instruments (lazy-loaded on demand): Violin (40), Viola (41), Cello (42), Contrabass (43), Trumpet (56), Oboe (68), Clarinet (71), Flute (73).
const BANKS = {
  core: { progs: new Set([0, 53, 115]), drumWoodblock: true },
  instruments: { progs: new Set([40, 41, 42, 43, 56, 68, 71, 73]), drumWoodblock: false },
};
if (!BANKS[BANK]) throw new Error(`unknown bank '${BANK}' (expected core or instruments)`);
const { progs: keep, drumWoodblock } = BANKS[BANK];
for (const p of [...bank.presets]) {
  if (!p.isGMGSDrum && p.bankMSB === 0 && p.bankLSB === 0 && keep.has(p.program)) continue;
  if (drumWoodblock && p.isGMGSDrum && p.program === 0) {
    for (let zi = p.zones.length - 1; zi >= 0; zi--) {
      const inst = p.zones[zi].instrument;
      if (!inst) { p.deleteZone(zi); continue; }
      for (let ii = inst.zones.length - 1; ii >= 0; ii--) {
        const kr = inst.zones[ii].keyRange;
        if (!kr || kr.max < 76 || kr.min > 77) inst.deleteZone(ii, true);
      }
      if (inst.zones.length === 0) p.deleteZone(zi);
    }
    continue;
  }
  bank.deletePreset(p);
}
bank.removeUnusedElements();
console.error(bank.presets.map(p => `${p.name} (${p.isGMGSDrum ? "drum:" : ""}${p.program})`).join(", "), bank.samples.length, "samples");

let useFfmpeg = false;
try {
  useFfmpeg = /\blibvorbis\b/.test(execFileSync("ffmpeg", ["-hide_banner", "-encoders"], { encoding: "utf8" }));
} catch {}

// Ogg Vorbis compression (build-time only): prefer ffmpeg libvorbis, fall back to sox.
const tmpDir = useFfmpeg ? null : fs.mkdtempSync(path.join(os.tmpdir(), "sf3-ogg-"));
const enc = async (audio, rate) => {
  const raw = Buffer.from(audio.buffer, audio.byteOffset, audio.byteLength);
  if (useFfmpeg) {
    const out = execFileSync("ffmpeg", ["-loglevel", "error", "-f", "f32le", "-ar", String(rate), "-ac", "1", "-i", "-",
      "-c:a", "libvorbis", "-q:a", Q, "-f", "ogg", "-"], { input: raw, maxBuffer: 1 << 28 });
    return new Uint8Array(out);
  }
  const rawPath = path.join(tmpDir, "in.f32");
  const oggPath = path.join(tmpDir, "out.ogg");
  fs.writeFileSync(rawPath, raw);
  execFileSync("sox", ["-q", "-D", "-t", "f32", "-r", String(rate), "-c", "1", rawPath, "-t", "ogg", "-C", Q, oggPath]);
  return new Uint8Array(fs.readFileSync(oggPath));
};
try {
  await bank.setSampleFormat({ format: "compressed", compressionFunction: enc, rejectOnFailure: true });
  const sf3 = bank.writeSF2();
  fs.writeFileSync(OUT, Buffer.from(sf3));
  console.error(OUT, sf3.byteLength);
} finally {
  if (tmpDir) fs.rmSync(tmpDir, { recursive: true, force: true });
}
