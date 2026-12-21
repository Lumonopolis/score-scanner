import fs from "node:fs";
import { execFileSync } from "node:child_process";
import { SoundBankLoader } from "spessasynth_core";
const SRC = process.argv[2], OUT = process.argv[3], Q = process.argv[4] || "3";
const buf = fs.readFileSync(SRC);
const bank = SoundBankLoader.fromArrayBuffer(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const keep = new Set([0, 53, 115]);   // Acoustic Grand ("Yamaha Grand Piano" in FluidR3), Voice Oohs ("Ohh Voices"), Woodblock (count-in click)
for (const p of [...bank.presets]) if (!(!p.isGMGSDrum && p.bankMSB === 0 && p.bankLSB === 0 && keep.has(p.program))) bank.deletePreset(p);
bank.removeUnusedElements();
console.error(bank.presets.map(p => `${p.name} (${p.program})`).join(", "), bank.samples.length, "samples");
// Ogg Vorbis through ffmpeg (build-time only): raw f32le mono in, ogg out
const enc = async (audio, rate) => {
  const raw = Buffer.from(audio.buffer, audio.byteOffset, audio.byteLength);
  const out = execFileSync("ffmpeg", ["-loglevel", "error", "-f", "f32le", "-ar", String(rate), "-ac", "1", "-i", "-",
    "-c:a", "libvorbis", "-q:a", Q, "-f", "ogg", "-"], { input: raw, maxBuffer: 1 << 28 });
  return new Uint8Array(out);
};
await bank.setSampleFormat({ format: "compressed", compressionFunction: enc, rejectOnFailure: true });
const sf3 = bank.writeSF2();
fs.writeFileSync(OUT, Buffer.from(sf3));
console.error(OUT, sf3.byteLength);
