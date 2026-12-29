const ns = "http://www.w3.org/2000/svg";
const ink = "#1e1b18", rose = "#f49ab1";
let serial = 0;

function drawing(width, height, body) {
  const graphic = document.createElementNS(ns, "svg");
  graphic.setAttribute("aria-hidden", "true");
  graphic.setAttribute("viewBox", `0 0 ${width} ${height}`);
  graphic.innerHTML = body;
  return graphic;
}

export function choir(mode, section) {
  let body = "";
  for (let row = 0; row < 2; row++) {
    for (let i = 0; i < 10; i++) {
      const angle = Math.PI * (1 - (i + .5) / 10);
      const r = 18 + row * 9;
      const mine = Math.floor((i * 2 + row) / 5) === section;
      const hollow = mode === "only" && !mine || mode === "without" && mine;
      const faint = mode === "loud" && !mine;
      const size = hollow ? 2.25 : faint ? 1.9 : mine && mode !== "equal" ? 3.55 : 2.65;
      body += `<circle cx="${30 + r * Math.cos(angle)}" cy="${32 - r * Math.sin(angle)}" r="${size}"
        fill="${hollow ? "none" : mine ? rose : ink}" stroke="${mine || hollow ? ink : "none"}"
        stroke-width=".9" opacity="${hollow || faint ? .55 : 1}"/>`;
    }
  }
  return drawing(60, 36, body + `<path d="M25 34h10" stroke="${ink}" stroke-width="1.8"/>`);
}

export function pitchPipe(key, small = false) {
  const id = "nickel-" + serial++;
  const names = ["C","C♯","D","E♭","E","F","F♯","G","A♭","A","B♭","B"];
  let body = `<defs><radialGradient id="${id}" cx="40%" cy="35%" r="75%">
    <stop stop-color="#f4f5f2"/><stop offset=".55" stop-color="#b9bcb8"/><stop offset="1" stop-color="#6f726f"/>
    </radialGradient></defs>
    <circle cx="55" cy="56" r="52" fill="url(#${id})"/>
    <circle cx="55" cy="56" r="21" fill="url(#${id})" stroke="#0003"/>`;
  names.forEach((name,i) => {
    const a = i * Math.PI / 6, x = Math.sin(a), y = -Math.cos(a);
    body += `<circle cx="${55 + x*44}" cy="${56 + y*44}" r="5" fill="#514f4b" stroke="${key === i ? rose : "none"}" stroke-width="${small ? 4 : 2}"/>`;
    if (!small) body += `<text x="${55 + x*31}" y="${59 + y*31}" font-size="9" opacity=".75">${name}</text>`;
  });
  return drawing(110,112,`<g fill="${ink}" text-anchor="middle" font-weight="600">${body}<text x="55" y="64" font-size="${small ? 28 : 24}">${names[key] || "–"}</text></g>`);
}

export function metronome() {
  const id = "walnut-" + serial++;
  return drawing(46,60,`<defs><linearGradient id="${id}"><stop stop-color="#5b3218"/><stop offset=".45" stop-color="#8a5229"/><stop offset="1" stop-color="#3e210f"/></linearGradient></defs>
    <path d="M15 3H31L43 51H3Z" fill="url(#${id})" stroke="#2a160a"/>
    <path d="M18 12H28L33 42H13Z" fill="#efe6cf" stroke="#2a160a"/>
    <path d="M20 15h6m-6 4h6m-6 4h6m-6 4h6m-6 4h6m-6 4h6m-6 4h6" stroke="${ink}" stroke-width=".7"/>
    <g class="sp-arm"><path d="M23 42V7" stroke="${ink}" stroke-width="1.8"/><rect x="18" y="19" width="10" height="8" fill="#c9a24b" stroke="#6d5420"/></g>
    <rect x="2" y="50" width="42" height="10" rx="1" fill="#3e210f"/>
    <path class="sp-triangle" d="M20 51L28 55 20 59Z" fill="#efe3c4"/>
    <path class="sp-pause" d="M20 52v6m6-6v6" stroke="#efe3c4" stroke-width="2.2"/>`);
}

export function speedRod(bpm, speed) {
  let ticks = "", marks = "";
  const x = v => 12 + 292 * (v / bpm - .4) / 1.2;
  if (!Number.isFinite(bpm) || bpm <= 0) bpm = 90;
  const step = bpm <= 55 ? 10 : bpm <= 125 ? 20 : bpm <= 240 ? 40 : Math.ceil(bpm / 60) * 10;
  for (let v = Math.ceil(.4*bpm*5/step)*step; v <= 8*bpm; v += step) {
    const p = x(v / 5), major = v % (step*5) === 0;
    ticks += `M${p} 33v${major ? 7 : 3}`;
    if (major) marks += `<text x="${p}" y="53">${v/5}</text>`;
  }
  for (const [v, name] of [[50,"Largo"],[80,"Andante"],[132,"Allegro"],[180,"Presto"]]) {
    const p = x(v);
    if (p >= 17 && p <= 296) marks += `<text x="${p}" y="15" font-style="italic" font-size="13">${name}</text>`;
  }
  return drawing(316,56,`<path d="M8 26H308" stroke="#8a8d89" stroke-width="6"/><path d="M8 24H308" stroke="#e6e8e4" stroke-width="2"/>
    <path d="${ticks}" stroke="${ink}" stroke-width=".65"/><g text-anchor="middle" fill="#534c42" font-size="12">${marks}</g>
    <g transform="translate(${x(bpm*speed)},0)"><path d="M-11 19H11L7 35H-7Z" fill="#c9a24b" stroke="#6d5420"/>
    <path d="M-9 21H2" stroke="#fff8dc"/><path d="M0 35v9" stroke="${ink}" stroke-width="1.4"/></g>`);
}

export function hairpin(value) {
  const p = 7 + 136 * value / 100, r = 13 * value / 100;
  const graphic = drawing(150, 40,`<path d="M7 20L${p} ${20-r}V${20+r}Z" fill="${rose}" opacity=".72"/>
    <path d="M143 7L7 20L143 33" fill="none" stroke="${ink}" stroke-width="1.6"/>
    <path d="M${p} ${14-r}v${12+2*r}" stroke="${ink}" stroke-width="2"/>`);
  graphic.setAttribute("preserveAspectRatio","none");
  return graphic;
}

export function noteValue({type, dots}) {
  const flags = type === "16th" ? 2 : type === "eighth" ? 1 : 0;
  const filled = flags || type === "quarter";
  let body = type === "whole" ? '<ellipse cx="11" cy="22" rx="7" ry="4.2" fill="none" stroke="currentColor" stroke-width="2.4"/>' :
    `<ellipse cx="9" cy="23" rx="5.4" ry="3.8" transform="rotate(-20 9 23)" fill="${filled ? ink : "none"}" stroke="${ink}" stroke-width="1.7"/>
    <path d="M14 22V4" stroke="${ink}" stroke-width="1.5"/>`;
  for (let i = 0; i < flags; i++) body += `<path d="M14 ${4+5*i}c1 4 7 5 6 11" fill="none" stroke="${ink}" stroke-width="1.8"/>`;
  if (dots) body += '<circle cx="21" cy="22" r="1.8"/>';
  return drawing(24,30,body);
}

export function highlight(score) {
  score.querySelectorAll(".sp-swipe").forEach(e => e.remove());
  for (const system of score.querySelectorAll("g.system")) {
    let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
    for (const staff of system.querySelectorAll("g.staff:not(.sp-other)")) {
      for (const line of staff.querySelectorAll(":scope > path")) {
        const b = line.getBBox();
        left = Math.min(left, b.x);
        right = Math.max(right, b.x + b.width);
        top = Math.min(top, b.y);
        bottom = Math.max(bottom, b.y + b.height);
      }
    }
    if (!(bottom > top)) continue;
    const path = (d, cls) => {
      const node = document.createElementNS(ns, "path");
      node.setAttribute("d", d);
      node.setAttribute("class", "sp-swipe " + cls);
      system.prepend(node);
    };
    const y = top - 207, z = bottom + 207;
    path(`M${left - 40} ${y + 50}Q${left - 70} ${z} ${left} ${z}
      L${right + 30} ${z - 40} Q${right + 65} ${y} ${right} ${y}Z`, "sp-marker");
    const x = left - 155;
    path(`M${x+80} ${y-28}q-80 -16 -80 30l10 ${z-y}q0 40 75 33`, "sp-bracket");
  }
}
