// Uncompressed ZIP writer (store method 0) with IEEE CRC32 for client-side multi-part MP3 downloads.
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

export function makeZip(entries) {
  if (entries.length > 0xffff) throw new RangeError("ZIP entry count exceeds 65535");
  const enc = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;
  for (const { name, data } of entries) {
    const nb = enc.encode(name);
    if (nb.length > 0xffff) throw new RangeError("ZIP filename too long");
    const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
    if (bytes.length > 0xffffffff || offset + 30 + nb.length + bytes.length > 0xffffffff) {
      throw new RangeError("ZIP archive exceeds 4 GiB ZIP32 limit");
    }
    const crc = crc32(bytes);
    const lh = new ArrayBuffer(30 + nb.length);
    const lv = new DataView(lh);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0x0800, true);
    lv.setUint16(12, 0x0021, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, bytes.length, true);
    lv.setUint32(22, bytes.length, true);
    lv.setUint16(26, nb.length, true);
    new Uint8Array(lh, 30).set(nb);
    localParts.push(new Uint8Array(lh), bytes);

    const ch = new ArrayBuffer(46 + nb.length);
    const cv = new DataView(ch);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(14, 0x0021, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, bytes.length, true);
    cv.setUint32(24, bytes.length, true);
    cv.setUint16(28, nb.length, true);
    cv.setUint32(42, offset, true);
    new Uint8Array(ch, 46).set(nb);
    centralParts.push(new Uint8Array(ch));
    offset += 30 + nb.length + bytes.length;
  }
  const centralSize = centralParts.reduce((s, p) => s + p.length, 0);
  if (offset + centralSize + 22 > 0xffffffff) throw new RangeError("ZIP archive exceeds 4 GiB ZIP32 limit");
  const eocd = new ArrayBuffer(22);
  const ev = new DataView(eocd);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  return new Blob([...localParts, ...centralParts, new Uint8Array(eocd)], { type: "application/zip" });
}
