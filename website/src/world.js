// The world of the launch film, drawn live: the lake, the road, the bridges and the traveller. Everything is a function of time.
// Scenes run only while they can be seen, and stand still for people who ask for less motion.
(() => {
'use strict';
const W = 1920, H = 1080;
const C = {
  ink: '#0b1a25', night: '#0a131b', night2: '#12202c', line: '#25394a', cream: '#f2ead6', white: '#f4f9fc', dim: '#8ea3b1',
  blue: '#6fb4ec', blueD: '#0a4c86', mint: '#4fd1a5', mintD: '#0b7a5b', amber: '#f0b45b', amberD: '#935000',
  violet: '#b7b3f5', violetD: '#5a4bb0', coral: '#ff8a80', slate: '#546878',
};
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const seg = (t, a, d) => clamp((t - a) / d);
const lerp = (a, b, k) => a + (b - a) * k;
const E = {
  out: x => x >= 1 ? 1 : 1 - Math.pow(2, -10 * clamp(x)),
  in: x => x <= 0 ? 0 : Math.pow(2, 10 * clamp(x) - 10),
  io: x => { x = clamp(x); return x < .5 ? 8 * x ** 4 : 1 - 8 * (1 - x) ** 4; },
  sine: x => .5 - .5 * Math.cos(Math.PI * clamp(x)),
  cub: x => 1 - (1 - clamp(x)) ** 3,
};
const spring = (t, f = 2.4, z = .42) => {           // step response of a damped oscillator
  if (t <= 0) return 0;
  const w = 2 * Math.PI * f, d = w * Math.sqrt(1 - z * z);
  return 1 - Math.exp(-z * w * t) * (Math.cos(d * t) + z * w / d * Math.sin(d * t));
};
const hash = n => { const s = Math.sin(n * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); };
const hash2 = (a, b) => hash(a * 57.31 + b * 131.7);
const noise = x => { const i = Math.floor(x), f = x - i, u = f * f * (3 - 2 * f); return lerp(hash(i), hash(i + 1), u); };
const fbm = x => noise(x) * .55 + noise(x * 2.1 + 9) * .28 + noise(x * 4.3 + 31) * .17;
const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const mix = (a, b, k) => { const p = rgb(a), q = rgb(b); return '#' + p.map((v, i) => Math.round(lerp(v, q[i], clamp(k))).toString(16).padStart(2, '0')).join(''); };
const canvas = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
const BAYER = (() => { let m = [[0]]; for (let k = 0; k < 3; k++) { const n = m.length, r = []; for (let y = 0; y < 2 * n; y++) { r.push([]); for (let x = 0; x < 2 * n; x++) r[y].push(4 * m[y % n][x % n] + [[0, 2], [3, 1]][y < n ? 0 : 1][x < n ? 0 : 1]); } m = r; } return m.map(r => r.map(v => (v + .5) / 64)); })();

// ---- paths ----
class Line {
  constructor(pts) { this.p = pts; this.s = [0]; for (let i = 1; i < pts.length; i++) this.s.push(this.s[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])); this.len = this.s[this.s.length - 1]; }
  static bez(a, b, c, d, n = 80) { const r = []; for (let i = 0; i <= n; i++) { const t = i / n, u = 1 - t; r.push([0, 1].map(k => u ** 3 * a[k] + 3 * u * u * t * b[k] + 3 * u * t * t * c[k] + t ** 3 * d[k])); } return r; }
  static fn(f, n = 200) { return new Line(Array.from({ length: n + 1 }, (_, i) => f(i / n))); }
  at(s) {
    s = clamp(s, 0, this.len); let lo = 0, hi = this.s.length - 1; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (this.s[m] <= s) lo = m; else hi = m; }
    const a = this.p[lo], b = this.p[hi], d = this.s[hi] - this.s[lo] || 1, k = (s - this.s[lo]) / d, dx = (b[0] - a[0]) / d, dy = (b[1] - a[1]) / d;
    return { x: lerp(a[0], b[0], k), y: lerp(a[1], b[1], k), nx: -dy, ny: dx, a: Math.atan2(dy, dx) };
  }
  trace(g, s0, s1, off = 0) { const n = Math.max(1, Math.ceil((s1 - s0) / 10)); g.beginPath(); for (let i = 0; i <= n; i++) { const q = this.at(lerp(s0, s1, i / n)); g[i ? 'lineTo' : 'moveTo'](q.x + q.nx * off, q.y + q.ny * off); } }
  stroke(g, w, col, s0 = 0, s1 = this.len, off = 0) { if (s1 <= s0) return; this.trace(g, s0, s1, off); g.lineWidth = w; g.strokeStyle = col; g.lineCap = g.lineJoin = 'round'; g.stroke(); }
}
const PAVE = { blue: ['#a5d3f7', '#6fb4ec', '#3d7fb8', '#1c4469'], violet: ['#d6d3fc', '#b7b3f5', '#7f78cf', '#3a3470'], mint: ['#93ebcb', '#4fd1a5', '#2a9a77', '#124c3b'], dayblue: ['#5fa6de', '#2f7dbd', '#125a97', '#08304f'], dayviolet: ['#a9a2ee', '#7b70d6', '#5a4bb0', '#2b2264'] };
// The paved path: slabs with a lit and a shaded side, joints between them, pixel grass at the edges.
function paved(g, L, w, s0, s1, { pal = PAVE.blue, slab = 58, grass = 0, t = 0, seed = 0 } = {}) {
  if (s1 <= s0) return;
  const quad = (a, b, o0, o1, col) => { g.fillStyle = col; g.beginPath(); const n = Math.max(1, Math.ceil((b - a) / 14)); for (let i = 0; i <= n; i++) { const q = L.at(lerp(a, b, i / n)); g.lineTo(q.x + q.nx * o0, q.y + q.ny * o0); } for (let i = n; i >= 0; i--) { const q = L.at(lerp(a, b, i / n)); g.lineTo(q.x + q.nx * o1, q.y + q.ny * o1); } g.fill(); };
  quad(s0, s1, -w / 2 - 4, w / 2 + 4, pal[3]);
  const rows = w >= 90 ? 3 : w >= 25 ? 2 : 1, rh = w / rows, gap = Math.max(1.5, Math.min(4, w * .05));   // flat stones in staggered rows
  for (let r = 0; r < rows; r++) { const off = r % 2 ? slab / 2 : 0, o0 = -w / 2 + r * rh + (r ? gap / 2 : 0), o1 = -w / 2 + (r + 1) * rh - (r < rows - 1 ? gap / 2 : 0);
    for (let i = Math.floor((s0 - off) / slab); i * slab + off < s1; i++) {
      const a = Math.max(s0, i * slab + off + gap / 2), b = Math.min(s1, (i + 1) * slab + off - gap / 2); if (b <= a) continue;
      const k = hash2(i * 3 + r, seed), col = k < .28 ? mix(pal[1], pal[2], .45) : k > .74 ? mix(pal[1], pal[0], .55) : pal[1];
      quad(a, b, o0, o1, col); quad(a, b, o0, o0 + Math.max(2, rh * .16), mix(col, pal[0], .6));
    } }
  if (grass) for (let i = Math.ceil(s0 / 97); i * 97 < s1 - 8; i++) for (const side of [-1, 1]) {
    if (hash2(i, side + seed) < .35) continue;
    const q = L.at(i * 97 + hash2(i, side) * 40), n = 3 + Math.floor(hash2(i, side * 7) * 3), u = grass;
    for (let j = 0; j < n; j++) { const l = 2 + Math.floor(hash2(i * 9 + j, side) * 4), sw = Math.sin(t * 2.4 + i + j) * .5; for (let k = 0; k < l; k++) { g.fillStyle = k > l - 2 ? pal[1] : pal[2]; g.fillRect(Math.round((q.x + (j - n / 2) * u * 1.6 + (j - n / 2) * k * u * .35 + sw * k * u * .3) / u) * u, Math.round((q.y + side * (w / 2 + 2 + k * u)) / u) * u, u, u); } }
  }
}
// The bridge. Every kind of claim is a structure of its own, laid between the same two abutments, flush with the road.
const BR = { x0: 664, x1: 1236, n: 11, s: 52, top: 795 };
const BCOL = [['#f2f5ee', '#cfdcdc'], ['#f6c678', '#d99a3a'], ['#ffffff', '#c9dbe5'], ['#6fe0ba', '#2fa583'], ['#a5d8fb', '#4f9fd8']];
function structure(g, st, place, t) {               // place(i) = [offset, opacity] of piece i
  const { x0, n, s, top } = BR, ink = C.ink, c = BCOL[st];
  const bar = (x, y, w, h, side) => { g.fillStyle = ink; g.fillRect(x - side, y - 4, w + 2 * side, h + 8); g.fillStyle = c[0]; g.fillRect(x, y, w, h); g.fillStyle = c[1]; g.fillRect(x, y + h * .62, w, h * .38); };
  const rod = (x, y, X, Y) => { for (const [w, q] of [[15, ink], [7, c[0]]]) { g.strokeStyle = q; g.lineWidth = w; g.lineCap = 'butt'; g.beginPath(); g.moveTo(x, y); g.lineTo(X, Y); g.stroke(); } };
  for (let pass = 0; pass < 2; pass++) for (let i = 0; i < n; i++) {
    const [dy, al] = place(i), x = x0 + i * s; if (al <= 0) continue; g.save(); g.globalAlpha *= al; g.translate(0, dy);
    if (pass === 0) {                                // behind the deck: bracing and arch
      if (st === 4) { if (i > 0 && i < n - 1) (i % 2 ? rod(x, top + 52, x + s, top + 8) : rod(x, top + 8, x + s, top + 52)); if (i > 0) rod(x, top + 8, x, top + 52); }
      if (st === 5) { const mid = 950, base = 900, f = (X, rx, ry) => { const q = 1 - ((X - mid) / rx) ** 2; return q > 0 ? base - ry * Math.sqrt(q) : base; }, edge = (rx, ry) => { for (let k = 0; k <= 13; k++) g.lineTo(x + k * s / 13, f(x + k * s / 13, rx, ry)); };
        g.fillStyle = '#5a4bb0'; g.beginPath(); g.moveTo(x + s + .6, top + 20); g.lineTo(x - .6, top + 20); edge(246, 62); g.fill();
        g.strokeStyle = 'rgba(33,26,84,.55)'; g.lineWidth = 3; g.beginPath(); for (const y of [846, 868, 890]) { const lim = f(x + s / 2, 264, 80); if (y < lim - 4) { g.moveTo(x, y); g.lineTo(x + s, y); } } g.stroke(); }
    } else {
      if (st === 0) { const y = 806 + Math.sin(t * 2.6 + i * 1.1) * 3; g.fillStyle = ink; g.beginPath(); g.arc(x + s / 2, y, 13, 0, 7); g.fill(); g.fillStyle = c[0]; g.beginPath(); g.arc(x + s / 2, y, 9, 0, 7); g.fill(); }
      if (st === 1) bar(x + 9, top + 3, s - 18, 15, 4);
      if (st === 2) bar(x - .4, top + 1, s + .8, 15, 0);
      if (st === 3 || st === 4) { bar(x - .4, top + 1, s + .8, 13, 0); bar(x - .4, top + 46, s + .8, 13, 0); }
      if (st === 5) paved(g, new Line([[x0, 806], [BR.x1, 806]]), 22, i * s, (i + 1) * s, { pal: PAVE.dayviolet, slab: s });
    }
    g.restore();
  }
  if (st === 5) for (let k = 0; k < 17; k++) {        // the ring of the arch, stone after stone from both sides
    const [dy, al] = place(Math.min(k, 16 - k) * 1.1); if (al <= 0) continue; const a0 = Math.PI * (1 + k / 17) + .008, a1 = Math.PI * (1 + (k + 1) / 17) - .008, P = (a, rx, ry) => [950 + Math.cos(a) * rx, 900 + Math.sin(a) * ry];
    g.save(); g.globalAlpha *= al; g.translate(0, dy); g.beginPath(); g.moveTo(...P(a0, 244, 60)); for (let q = 0; q <= 4; q++) g.lineTo(...P(lerp(a0, a1, q / 4), 262, 78)); for (let q = 4; q >= 0; q--) g.lineTo(...P(lerp(a0, a1, q / 4), 244, 60)); g.closePath(); g.lineWidth = 6; g.lineJoin = 'round'; g.strokeStyle = '#211a54'; g.stroke(); g.fillStyle = mix('#a9a2ee', '#c9c4fb', hash(k)); g.fill(); g.restore();
  }
}
function abutments(g) {
  for (const [x, m] of [[BR.x0, 1], [BR.x1, -1]]) { const a = m > 0 ? x - 4 : x - 40; g.fillStyle = C.ink; g.fillRect(a, 817, 44, 92); for (let r = 0; r < 4; r++) { const y = 822 + r * 21.5; g.fillStyle = r % 2 ? '#2f5a74' : '#386781'; g.fillRect(a + 4, y, 36, 17.5); g.fillStyle = '#5b8aa3'; g.fillRect(a + 4, y, 36, 4); g.fillStyle = C.ink; g.fillRect(a + (r % 2 ? 14 : 25), y, 4, 17.5); } }
}
function bridge(g, st, a, t) {
  if (st && a < .75) structure(g, st - 1, i => [0, 1 - clamp(((a - .03 - i * .034) / .3 - .45) / .2)], t);      // the old deck stays until its new piece lies on it
  structure(g, st, i => { const u = (a - .03 - i * .034) / .3, k = E.out(u); return [u <= 0 ? 0 : -(1 - k) * 110, clamp(u * 3)]; }, t);
  abutments(g);
}
const LOBE = new Path2D('M-10.3-186C-10.3-191.1-10-230.5-10.3-232C-10.7-233.6-11.5-235.1-12.8-236.1C-16.2-239.1-23.6-237.3-27.8-236.3C-62.5-228.6-96.1-205.1-109.3-171.2C-112.4-163.2-114.1-153.2-116.1-144.8C-123-115.8-128.7-97.5-145.4-72C-154.3-58.4-167.4-42.7-179.2-31.6C-199-12.9-223.4 1.7-232.6 28C-240.4 50.3-238.8 70.8-229.2 92.2C-227.5 96-224.3 102.9-221 105.3C-218.6 107.1-215.3 107.4-212.5 106.6C-207.8 105.1-117.4 54.6-109 49.1C-99.4 42.8-89.3 34.6-81 26.8C-59.8 6.6-42.5-17.9-30.5-44.5C-7.3-95.9-10.3-131.9-10.3-186Z');
const FOOT = new Path2D('M0 45.8C-8.4 45.4-21.2 46.6-29.8 47.6C-86.5 53.9-118.2 76.3-166.8 102.7C-172.4 105.8-202.9 121.7-205.1 124.8C-207.7 128.5-205.8 132.9-203.6 136.2C-190.3 156.9-166.9 174.4-142.2 178.4C-91.2 186.6-65.5 151.4 0 148.5C65.5 151.4 91.2 186.6 142.2 178.4C166.9 174.4 190.3 156.9 203.6 136.2C205.8 132.9 207.7 128.5 205.1 124.8C202.9 121.7 172.4 105.8 166.8 102.7C118.2 76.3 86.5 53.9 29.8 47.6C21.2 46.6 8.4 45.4 0 45.8Z');
// ---- pixel sprites: drawn small, hardened, enlarged without smoothing ----
const spr = canvas(112, 112), sg = spr.getContext('2d', { willReadFrequently: true });
/** The traveller: hat, scarf, coat, a pack with a rolled paper, and a staff with a lamp. `u` is the size of one unit; a pixel is half of it.
 *  The shades come from `col`, so he can be dark by day and light at night. `tail` 0 leaves out the short end of the scarf. */
function traveller(g, x, y, ph, { u = 4, moving = 1, col = C.ink, scarf = '#2f7dbd', face = '#e9d3b0', flip = 1, tail = 1, lamp = 1 } = {}) {
  const st = Math.sin(ph) * moving, bob = Math.abs(Math.cos(ph)) * 1.4 * moving, mid = mix(col, '#5f8aa6', .3), lit = mix(col, '#a9cfe6', .62), wool = mix(scarf, C.ink, .28), hide = '#8a6238';
  const poly = (c, ...p) => { sg.fillStyle = c; sg.beginPath(); for (let i = 0; i < p.length; i += 2) sg.lineTo(p[i], p[i + 1]); sg.fill(); }, rect = (c, ...p) => { sg.fillStyle = c; sg.fillRect(...p); }, line = (c, w, ...p) => { sg.strokeStyle = c; sg.lineWidth = w; sg.beginPath(); for (let i = 0; i < p.length; i += 2) sg.lineTo(p[i], p[i + 1]); sg.stroke(); };
  sg.clearRect(0, 0, 112, 112); sg.save(); sg.scale(2, 2); sg.translate(28, 52); sg.lineCap = sg.lineJoin = 'round';
  for (const m of [-1, 1]) { const a = st * m, lift = Math.max(0, Math.cos(ph) * m) * 3 * moving, c = m < 0 ? col : mix(col, mid, .6); line(c, 3.4, (1 - moving) * m * 1.8, -15 - bob, a * 3.6 + 1 + (1 - moving) * m * 1.8, -8 - lift * .4, a * 7 + (1 - moving) * m * 2, -2 - lift); line(m < 0 ? col : mix(hide, col, .55), 3, a * 7 + (1 - moving) * m * 2, -1.5 - lift, a * 7 + 2.6 + (1 - moving) * m * 2, -1.5 - lift); }
  sg.translate(0, -bob);
  rect(hide, -11.5, -31.5, 7.5, 11.5); rect(mix(hide, C.ink, .35), -11.5, -23, 7.5, 3); rect(mix(hide, '#ffffff', .25), -11.5, -31.5, 7.5, 1); rect('#f2ead6', -13, -35.5, 9.5, 3.5); rect('#c9bb96', -13, -33, 9.5, 1); rect(hide, -9.5, -35.5, 1.5, 3.5);
  poly(col, -5, -33, 4.6, -33, 6.4, -23, 8.6 - st, -11, 3, -9.4, -4, -10.4, -10 - st * 2, -9);
  poly(mid, -3, -21, -.6, -21, -1.6 - st, -10, -5 - st * 1.6, -10.4); poly(mid, 2, -31, 3.4, -31, 5 - st * .6, -11, 3.2 - st * .6, -10.4); poly(lit, 3.8, -32, 4.8, -32, 6.6, -23, 8.8 - st, -11.4, 7.4 - st, -11, 5.4, -23);
  line(hide, 1.4, -3.4, -32, 3.6, -22.6); rect(hide, -5.6, -22.6, 12, 1.8); rect('#f0b45b', 2.4, -22.9, 2, 2.4);
  sg.fillStyle = face; sg.beginPath(); sg.arc(1.6, -37, 4.2, 0, 7); sg.fill(); rect(face, 5, -38, 1.6, 1.6); rect(mix(face, '#7a4a30', .42), -2.4, -40.4, 8, 2.2); rect(mix(face, '#7a4a30', .42), -2.6, -38.5, 1.6, 5); rect(mix(face, C.ink, .85), 3.4, -37.8, 1, 1.4);
  poly(col, -5, -40, -3, -45.4, -2.4, -48.4, 1.6, -50.6, 3, -48, 4, -45.4, 6.4, -40); poly(lit, 3, -47.6, 4, -45.4, 6.4, -40.4, 4.8, -40.4); poly(mid, -1.6, -47.6, .2, -49, .6, -43, -1.6, -43); rect(scarf, -4.4, -43, 10, 2); sg.fillStyle = col; sg.beginPath(); sg.ellipse(1, -40, 10.4, 1.9, 0, 0, 7); sg.fill(); rect(lit, 2, -41.6, 8, .9);
  rect(scarf, -5, -34.6, 11, 4.4); rect(wool, -5, -31.6, 11, 1.4); rect(mix(scarf, '#ffffff', .4), .5, -34.6, 5.5, 1); rect(wool, -1.6, -34.6, 1, 3);
  if (tail) { poly(scarf, -4, -34, -13 - st, -31 + Math.sin(ph * 1.3) * 2.4, -12 - st, -27 + Math.sin(ph * 1.3 + 1) * 2.4, -4, -30); poly(wool, -4, -31, -12.5 - st, -28.4 + Math.sin(ph * 1.3 + .7) * 2.4, -12 - st, -27 + Math.sin(ph * 1.3 + 1) * 2.4, -4, -30); }
  const hx = 11.6 + st * 3.4, wood = mix('#6b4a2b', col, .25); line(wood, 1.9, 12.6 + st * 2.4, -43, 10 + st * 5, bob); line('#b98a55', .6, 13 + st * 2.4, -43, 10.5 + st * 5, bob);
  line(col, 4, 2.6, -29.6, 5.6, -24.4, hx - 2, -25); line(mid, 1.6, 3.2, -29.8, 6, -25.4, hx - 2.4, -26); rect(scarf, hx - 2.8, -26.6, 1.2, 3.6); sg.fillStyle = face; sg.beginPath(); sg.arc(hx, -25, 1.7, 0, 7); sg.fill();
  const lx = 12.6 + st * 2.4; rect(col, lx - 3, -50, 6, 7.4); rect(lamp ? '#ffe3a0' : '#3c6178', lx - 2, -48.6, 4, 4.8); if (lamp) rect('#fffaea', lx - 1, -47.6, 2, 2.8); rect(col, lx - 3.6, -50, 7.2, 1.2); rect(col, lx - 1, -51.4, 2, 1.6);
  sg.restore();
  const d = sg.getImageData(0, 0, 112, 112); for (let i = 3; i < d.data.length; i += 4) d.data[i] = d.data[i] > 118 ? 255 : 0; sg.putImageData(d, 0, 0);
  g.save(); g.imageSmoothingEnabled = false; g.translate(Math.round(x / u) * u, Math.round(y / u) * u); g.scale(flip, 1); g.drawImage(spr, -28 * u, -52 * u, 56 * u, 56 * u); g.restore();
}
/** Lamplight: one patch of dots that grow fewer from the middle outwards, enlarged like the land. */
const HALO = (() => { const n = 48, c = canvas(n, n), q = c.getContext('2d'); q.fillStyle = '#ffe3a0'; for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const v = 1 - Math.hypot(x - 23.5, y - 23.5) / 24; if (v > 0 && v * v * 1.1 > BAYER[y & 7][x & 7]) q.fillRect(x, y, 1, 1); } return c; })();
const halo = (g, x, y, r, a) => { g.save(); g.imageSmoothingEnabled = false; g.globalAlpha = a; g.drawImage(HALO, x - r, y - r, 2 * r, 2 * r); g.restore(); };
function birds(g, t, n = 7, col = C.ink, y0 = 90, yr = 330) {
  for (let i = 0; i < n; i++) { const u = i % 3 ? 4 : 6, x = ((hash(i) * 2300 + t * (34 + 26 * hash(i + 9))) % 2300) - 150, y = y0 + hash(i + 4) * yr + Math.sin(t * .8 + i) * 14, f = Math.round(Math.sin(t * 9 + i * 2) * 1.6); g.fillStyle = col;
    [[-3, f], [-2, f * .6], [-1, 0], [0, 1], [1, 0], [2, f * .6], [3, f]].forEach(([a, b]) => g.fillRect(Math.round(x / u + a) * u, Math.round(y / u - b) * u, u, u)); }
}

// ---- the land: 480 x 270 pixels, few colours, ordered dither ----
const LW = W / 4, LH = H / 4;
const u32 = h => { const [r, g, b] = rgb(h); return (255 << 24 | b << 16 | g << 8 | r) >>> 0; };
const ramp = a => a.map(u32);
const DAY = {
  sky: ramp(['#fbf1d6', '#f1e2bd', '#dfd6bd', '#c3cdc6', '#a4bdc5', '#86a9ba', '#6d95ab']), sun: u32('#fffaea'),
  ridge: [ramp(['#b9c9c9', '#9db6bf', '#8aa8b5']), ramp(['#93afb9', '#7397a8', '#5d8399']), ramp(['#66899c', '#456d85', '#335a73']), ramp(['#3c6178', '#234a62', '#173a51'])],
  water: ramp(['#e9dfc4', '#9db9bf', '#5f8a9e', '#33617b', '#1d4a63', '#123750']), rock: ramp(['#3c6178', '#1c3f54', '#102c3e', '#0a1f2d']), grass: ramp(['#0b1a25', '#12293a', '#1d4058', '#3a6f8d']),
};
const PIECE = [[LOBE, 1, -122, -66], [FOOT, 1, 0, 112], [LOBE, -1, 122, -66]], PCOL = [['#6fb4ec', '#a5d3f7', '#1c5a8f'], ['#4fd1a5', '#a5f0d8', '#17775a'], ['#a29cf0', '#d6d3fc', '#5a4bb0']];
// One piece, placed by its own centre. Inside it runs what it stands for: lines of a paper, a computed curve, steps of a proof.
function piece(g, i, x, y, s, rot, t, { ink = 0, col = C.white, p = 1, depth = 0 } = {}) {
  const [path, m, ox, oy] = PIECE[i], K = PCOL[i]; g.save(); g.translate(x, y); g.rotate(rot); g.scale(s, s);
  const shape = () => { g.save(); g.translate(-ox, -oy); g.scale(m, 1); g.fill(path); g.restore(); };
  if (depth > 0) { g.fillStyle = K[2]; for (let k = 7; k >= 1; k--) { g.save(); g.translate(0, k / 7 * depth); shape(); g.restore(); } }
  g.fillStyle = mix(K[0], col, ink); shape();
  if (ink < 1) { g.save(); g.beginPath(); const c = new Path2D(); c.addPath(path, new DOMMatrix([m, 0, 0, 1, -ox, -oy])); g.clip(c); g.globalAlpha *= 1 - ink; g.lineCap = g.lineJoin = 'round';
    if (i === 0) for (let k = 0; k < 13; k++) { const yy = -190 + ((k * 32 + t * 46) % 416), l = 70 + 120 * hash(k); g.fillStyle = k % 4 === 1 ? '#f4f9fc' : K[2]; g.globalAlpha = (1 - ink) * (k % 4 === 1 ? 1 : .5); g.fillRect(-96 + 26 * hash(k + 5), yy, l * p, 11); }
    if (i === 1) for (let k = 0; k < 4; k++) { g.beginPath(); for (let u = -220; u <= lerp(-220, 220, p); u += 6) g.lineTo(u, (k - 1.5) * 30 + Math.sin(u * .035 + t * 6 + k * .9) * 22 * Math.exp(-((u / 170) ** 2))); g.strokeStyle = k === 1 ? '#f4f9fc' : K[2]; g.lineWidth = k === 1 ? 9 : 6; g.globalAlpha = (1 - ink) * (k === 1 ? 1 : .55); g.stroke(); }
    if (i === 2) for (let a = -3; a < 4; a++) for (let b = -4; b < 5; b++) { const h = hash2(a, b), on = clamp((t - .2 - (a + b + 7) * .05) / .16); g.globalAlpha = (1 - ink) * on * (h > .6 ? 1 : .55); g.strokeStyle = h > .6 ? '#f4f9fc' : K[2]; g.lineWidth = 8; const X = a * 46, Y = b * 46; g.beginPath(); g.moveTo(X - 13, Y + 1); g.lineTo(X - 4, Y + 10); g.lineTo(X + 13, Y - 10); g.stroke(); }
    g.restore(); }
  g.restore();
}
// One land for each scene: a small canvas of its own that the browser enlarges. Sky, hills and cliffs are drawn once. After that
// only the lake and the grass change, ten times a second, and the lake repeats itself after five seconds.
function makeLand({ cam = 0, chasm = null, horizon = 176, sunx = 318, suny = 118, ground = 200 } = {}) {
  const cv = canvas(LW, LH), lg = cv.getContext('2d'), img = lg.createImageData(LW, LH), px = new Uint32Array(img.data.buffer), D = DAY;
  const base = new Uint32Array(LW * LH), top = horizon + 9, blades = chasm ? 1 : 3, y0 = chasm ? top : Math.min(top, LH - 40);
  const depth = new Float32Array(LW * LH), glint = new Float32Array(LW * LH), near = new Int16Array(LW); let last = -1;
  const F = [.06, .16, .34, .6], foot = [horizon - 8, horizon - 2, horizon + 4, horizon + 12], amp = [52, 44, 34, 22], fr = [.012, .017, .024, .034], hs = [];
  for (let k = 0; k < 4; k++) { const a = new Float32Array(LW); for (let x = 0; x < LW; x++) { const X = (x + cam * F[k] + 400 * k) * fr[k]; a[x] = foot[k] - amp[k] * Math.pow(fbm(X), 1.35) * (k === 1 ? 1.3 : 1) - (k === 0 ? 14 * Math.exp(-(((x + cam * .06) - 330) ** 2) / 5200) : 0); } hs.push(a); }
  for (let x = 0; x < LW; x++) {
    const wx = x + cam; let gy = 1e9, edge = 99;
    if (chasm) { const l = chasm[0], r = chasm[1]; if (wx < l) { gy = ground; edge = l - wx; } else if (wx > r) { gy = ground; edge = wx - r; } }
    near[x] = chasm ? (gy < 1e9 && edge > 1 ? gy : 0) : LH;
    for (let y = 0; y < LH; y++) {
      const b = BAYER[y & 7][x & 7], at = y * LW + x; let c = 0;
      if (y < top) {
        const dx = x - sunx, dy = y - suny, dd = Math.sqrt(dx * dx + dy * dy);
        if (dd < 17) c = D.sun; else { const v = (1 - y / horizon) * 1.05 + .13 - .42 * Math.exp(-dd / 46) - .12 * Math.exp(-dd / 130); c = D.sky[clamp(Math.floor(clamp(v) * 6 + b), 0, 6)]; }
        for (let k = 0; k < 4; k++) if (y > hs[k][x]) { const d = y - hs[k][x], v = 1.75 - d / (13 + k * 6); let q = clamp(Math.floor(v + b), 0, 2); if (k > 0 && Math.floor(d) % (8 + k * 2) === 0 && d > 3 && b < .75) q = Math.max(0, q - 1); c = D.ridge[k][q]; }
      } else { const d = (y - top + 1) / (LH - top + 1); depth[at] = 1.5 + d * 3.6 + b; glint[at] = 2.6 * Math.exp(-(((x - sunx) / (9 + d * 40)) ** 2)); }
      if (gy < 1e9) {                                                 // cliffs
        const dep = y - gy, rough = 5 * fbm((y + (wx > 260 ? 400 : 0)) * .09) + dep * .06 - 3;
        if (dep >= 0 && edge > rough) { let v = .6 + dep / 26 + (edge - rough < 5 ? -.7 : 0) + (fbm(wx * .05 + 7) - .5); if ((Math.floor(dep + fbm(wx * .03) * 16)) % 11 === 0) v -= .8; c = D.rock[clamp(Math.floor(v + b), 0, 3)]; if (dep < 2) c = D.grass[3]; }
      }
      base[at] = c;                                                   // 0: water, which moves
    }
  }
  px.set(base);
  const grass = [];
  for (let x = 0; x < LW; x++) if (near[x]) for (let k = 0; k < blades; k++) { const wx = x + cam, h1 = hash2(Math.floor(wx * (1 + k * .13)), k), len = (chasm ? 7 : 26 - k * 7) * h1 * h1; if (len > 0) grass.push([x, near[x], k, len, wx * .05 + k]); }
  const update = t => {
    const n = Math.floor(t * 10) % 50; if (n === last) return; const first = last < 0; last = n; const f1 = n / 50 * 2 * Math.PI, f2 = f1 * 2;
    for (let y = y0; y < LH; y++) for (let x = 0, at = y * LW; x < LW; x++, at++) {
      if (base[at]) { px[at] = base[at]; continue; }
      const w = Math.sin(y * 1.9 + Math.sin(x * .06 + f1 + y) * 2.2 + f2); px[at] = D.water[clamp(Math.floor(depth[at] + w * .42 - glint[at] * (.5 + .5 * w)), 0, 5)];
    }
    if (chasm) for (let at = (ground - 8) * LW; at < y0 * LW; at++) px[at] = base[at];
    for (const [x, y1, k, len, p] of grass) { const sway = Math.round(Math.sin(f1 + p) * len * .1); for (let j = 0; j < len; j++) { const yy = y1 - 1 - j, xx = x + Math.round(sway * (j / len) ** 2); if (xx >= 0 && xx < LW && yy >= 0) px[yy * LW + xx] = D.grass[chasm ? (j > len - 2 ? 3 : 2) : clamp((j > len - 3 ? 1 : 0) + (2 - k), 0, 3)]; } }
    const from = first ? 0 : Math.min(y0, chasm ? ground - 8 : y0); lg.putImageData(img, 0, 0, 0, from, LW, LH - from);
  };
  return { cv, update };
}

// ---- scenes ----------------------------------------------------------------------------------------------------------------
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const SKY = '#6d95ab';

/** Two layers that cover their box with the 1920 x 1080 scene: the land, which the browser enlarges, and a canvas for what moves.
 *  On a narrow box at least `need` units stay visible: the scene then stands at the bottom, and the sky goes on above it.
 *  `paint` gets the time, the time since the last picture, and the view: its scale and the highest scene line that can be seen. */
function stage(cv, { focus, need, paint, land }) {
  const g = cv.getContext('2d'), ground = document.createElement('div'), view = { scale: 1, unit: 1, top: 0, id: 0, at: (a, b) => `${x + a * view.unit}px ${y + b * view.unit}px` }; ground.className = 'ground'; ground.append(land.cv); cv.before(ground);
  let seen = false, t0 = null, before = 0, w = 0, h = 0, k = 1, best = 1.5, slow = 0, x = 0, y = 0;
  const place = () => { const s = view.unit, nx = clamp(w / 2 - focus() * s, w - W * s, 0); y = h - H * s; if (nx !== x || !land.cv.style.width) { x = nx; } land.cv.style.width = W * s + 'px'; land.cv.style.height = H * s + 'px'; land.cv.style.transform = `translate(${x}px, ${y}px)`; };
  const fit = () => {
    const r = cv.getBoundingClientRect(); w = r.width; h = r.height; if (!w || !h) return;
    k = Math.min(devicePixelRatio || 1, best, Math.max(1, Math.sqrt(3e6 / (w * h)))); if (best < 1) k = best; cv.width = Math.round(w * k); cv.height = Math.round(h * k);
    let s = Math.max(w / W, h / H); if (w / s < need) s = w / need; view.unit = s; view.scale = s * k; view.top = -(h - H * s) / s; view.id++; place();
  };
  let atFocus = null;
  const draw = now => {
    if (!w || !h) return; if (t0 === null) t0 = now; const t = still ? 20 : (now - t0) / 1000, dt = Math.min(.1, (now - before) / 1000);
    const f = focus(); if (f !== atFocus) { atFocus = f; place(); }
    land.update(t); g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, cv.width, cv.height); g.setTransform(view.scale, 0, 0, view.scale, k * x, k * y); g.save(); paint(g, t, dt, view); g.restore();
  };
  // Never more than about 60 pictures a second. A computer that cannot follow gets a coarser canvas instead of a slower one.
  const loop = now => {
    if (!seen) return; requestAnimationFrame(loop); const gap = now - before; if (gap < 13) return;
    slow = gap > 24 && gap < 200 ? slow + 1 : Math.max(0, slow - .5); if (slow > 24 && best > .6) { best = (Math.min(best, k)) * .75; slow = 0; fit(); }
    draw(now); before = now;
  };
  fit(); let resizing = 0; addEventListener('resize', () => { cancelAnimationFrame(resizing); resizing = requestAnimationFrame(() => { fit(); draw(performance.now()); }); });
  new IntersectionObserver(([e]) => { const was = seen; seen = e.isIntersecting && !still; if (e.isIntersecting && still) draw(0); if (seen && !was) { before = performance.now(); requestAnimationFrame(loop); } }, { rootMargin: '80px' }).observe(cv);
  return { redraw: () => draw(performance.now()) };
}

/** The coloured mark. Its three parts fly in one after the other and then stay, almost still. */
function emblem(g, t, x, y, s) {
  const from = [[-900, -420, -1.4], [0, 900, .8], [900, -420, 1.4]];
  [0, 2, 1].forEach((i, n) => { const a = t - .25 - n * .22; if (a <= 0) return; const p = spring(a, 1.5, .66), d = from[i];
    piece(g, i, x + PIECE[i][2] * s + d[0] * (1 - p), y + PIECE[i][3] * s + d[1] * (1 - p) + Math.sin(t * 1.1 + i * .7) * 4, s, d[2] * (1 - p), t * .22 + 4, { p: E.out(a / .9), depth: 16 }); });
}
/** Birds, but none behind the words on the left of a wide page. */
function flock(g, t, n, y0, yr, from) { g.save(); if (innerWidth >= 900) { g.beginPath(); g.rect(from, 0, W, H); g.clip(); } birds(g, t, n, C.ink, y0, yr); g.restore(); }
/** The road to the horizon, laid from stones. `u` runs across it from -1 to 1, `z` is the distance. */
const ROAD = { vx: 1408, vy: 742, ox: -560, hw: 345, dh: 345 }, on = (u, z) => [ROAD.vx + (ROAD.ox + u * ROAD.hw) / z, ROAD.vy + ROAD.dh / z];
const quad = (g, p, c) => { g.fillStyle = c; g.beginPath(); for (const q of p) g.lineTo(q[0], q[1]); g.fill(); };
const ROWS = Array.from({ length: 72 }, (_, k) => { const z = .9 + k * .34, a = z + .02, b = z + .32, off = k % 2 ? .25 : 0, list = []; for (let c = -1; c < 4; c++) { const l = Math.max(-1, -1 + (c + off * 2) * .5 + .018), r = Math.min(1, -1 + (c + 1 + off * 2) * .5 - .018); if (r > l) list.push({ l, r, h: hash2(k, c), open: r - l > .3 && hash2(k + 40, c * 3) < .2 }); } return { k, a, b, y: on(0, (a + b) / 2)[1], list }; });
const STONE = PAVE.dayblue, stoneBlue = h => h < .3 ? mix(STONE[1], STONE[2], .5) : h > .72 ? mix(STONE[1], STONE[0], .5) : STONE[1];
/** The body of the road: its flank towards the eye, with piers that stand in the water, and the dark bed under the stones. */
function bed(g, near = .9, far = 80) {
  for (let k = 26; k >= 0; k--) { const a = 1.05 + k * .9, b = a + .3; if (a < near || a > far) continue; const p = on(1.06, a), q = on(1.06, b); quad(g, [[p[0], p[1] + 30 / a], [q[0], q[1] + 30 / b], [q[0], q[1] + 150 / b], [p[0], p[1] + 150 / a]], '#0a2a42'); quad(g, [[p[0] - 46 / a, p[1] + 30 / a], p, [p[0], p[1] + 150 / a], [p[0] - 46 / a, p[1] + 150 / a]], '#123f5e'); }
  const p = on(1.06, near), q = on(1.06, far); quad(g, [p, q, [q[0], q[1] + 44 / far], [p[0], p[1] + 44 / near]], '#0d3552'); quad(g, [p, q, [q[0], q[1] + 9 / far], [p[0], p[1] + 9 / near]], '#5fa6de');
  quad(g, [on(-1.06, near), on(1.06, near), on(1.06, far), on(-1.06, far)], '#08304f');
}
/** One stone. `kind`: 0 as laid, 1 walked on and checked, or left open where nothing could be checked. */
function stone(g, row, s, kind, dy = 0) {
  const { a, b } = row, { l, r, h } = s, at = (u, v) => { const p = on(lerp(l, r, u), lerp(a, b, v)); p[1] += dy; return p; }, face = kind ? (s.open ? (h > .5 ? '#f0b45b' : '#e5a544') : h < .3 ? '#2fae86' : h > .72 ? '#5fd9b0' : '#43c499') : stoneBlue(h);
  const sun = clamp((a - 3.2) / 13), tone = mix(face, '#ffe2ae', .62 * sun * (.6 + .4 * h)); quad(g, [at(0, 0), at(1, 0), at(1, 1), at(0, 1)], tone); if (a > 7) return;
  for (let i = 0; i < (a < 4.5 ? 7 : 3); i++) { const u = .05 + .8 * hash2(h * 91, i), v = .16 + .6 * hash2(i, h * 57), w = .03 + .11 * hash2(h * 13, i + 5); quad(g, [at(u, v), at(u + w, v), at(u + w, v + .07), at(u, v + .07)], mix(tone, i % 3 ? '#0b2b44' : '#ffffff', i % 3 ? .16 : .13)); }
  quad(g, [at(0, 0), at(1, 0), at(1, .09), at(0, .09)], mix(tone, '#06263c', .3)); quad(g, [at(0, .88), at(1, .88), at(1, 1), at(0, 1)], mix(tone, '#ffffff', .3)); quad(g, [at(1 - .02 / (r - l), 0), at(1, 0), at(1, 1), at(1 - .02 / (r - l), 1)], mix(tone, '#ffe2ae', .4));
  if (!kind || r - l < .3) return;
  g.lineCap = g.lineJoin = 'round'; g.lineWidth = 12 / a; g.strokeStyle = s.open ? '#6b3a00' : '#f4f9fc'; g.beginPath();
  if (s.open) { g.setLineDash([16 / a, 17 / a]); for (let i = 0; i <= 20; i++) g.lineTo(...at(.5 + .17 * Math.cos(i * .314), .46 + .27 * Math.sin(i * .314))); } else for (const [u, v] of [[.36, .46], [.46, .24], [.66, .7]]) g.lineTo(...at(u, v));
  g.stroke(); g.setLineDash([]);
}
/** The road as it lies, twice: blue, and as it looks once he has walked it. Both are drawn once and kept. */
function makeRoad() {
  let id = -1, kept = [];
  const keep = view => { id = view.id; kept = [0, 1].map(kind => { const c = canvas(Math.ceil(W * view.scale), Math.ceil((H - ROAD.vy) * view.scale)), q = c.getContext('2d'); q.scale(view.scale, view.scale); q.translate(0, -ROAD.vy); bed(q); for (let i = ROWS.length - 1; i >= 0; i--) for (const s of ROWS[i].list) stone(q, ROWS[i], s, kind); return c; }); };
  const show = (g, c, y0, y1, view) => { if (y1 <= y0) return; g.save(); g.beginPath(); g.rect(0, y0, W, y1 - y0); g.clip(); g.drawImage(c, 0, ROAD.vy, W, c.height / view.scale); g.restore(); };
  return (g, t, view, feet, wave) => {
    if (id !== view.id) keep(view);
    if (t < LAID) {                                                   // the stones fall into place, from the eye to the horizon
      const front = lerp(.9, 80, seg(t, .1, 1.5) ** 3); bed(g, .9, Math.max(1, front));
      for (let i = ROWS.length - 1; i >= 0; i--) { const row = ROWS[i]; row.list.forEach((s, c) => { const u = t - .15 - Math.min(i, 34) * .036 - s.h * .14; if (u <= 0) return; const p = spring(u, 2.3, .55); g.globalAlpha = clamp(u * 7); stone(g, row, s, 0, -(1 - p) * 330 / Math.sqrt(row.a));
        const w = u - .13; if (i < 12 && w > 0 && w < .55 && (c === 0 || c === row.list.length - 1)) for (let n = 0; n < 7; n++) { const e = on(c ? 1.06 : -1.06, row.a), x = e[0] + (c ? 1 : -1) * (hash2(i, n) * 260 * w + 6) / row.a ** .5, y = e[1] + (20 - 420 * hash2(n, i) * w + 900 * w * w) / row.a ** .5, z = Math.max(3, 9 / row.a ** .5); g.fillStyle = n % 3 ? '#9fd0f2' : '#f4f9fc'; g.globalAlpha = 1 - w / .55; g.fillRect(x, y, z, z); }
        g.globalAlpha = 1; }); }
      return;
    }
    show(g, kept[0], ROAD.vy, feet, view); show(g, kept[1], feet, H, view);
    if (wave > 0) for (const row of ROWS) { const hit = Math.exp(-((Math.log(row.a / wave) / .17) ** 2)); if (hit < .04) continue; g.globalAlpha = hit * .85; for (const s of row.list) quad(g, [on(s.l, row.a), on(s.r, row.a), on(s.r, row.b), on(s.l, row.b)], '#fff6dc'); g.globalAlpha = 1; }
  };
}
const LAID = 2.5, LAMPS = [1.42, 2.05, 3, 4.4, 6.6, 10, 15];
/** A lantern at the edge of the road. `lit` grows from 0 to 1 when the light of the staff has reached it. */
function lantern(g, side, z, up, lit, t) {
  const [x, y] = on(side * 1.03, z), q = 1 / z, top = y - 236 * q * up; if (up <= 0) return; const box = (a, b, w, h, c) => { g.fillStyle = c; g.fillRect(x + a * q, top + b * q, w * q, h * q); };
  if (side > 0 && lit > 0) for (let i = 0; i < 9; i++) { const w = (30 - i * 2 + 12 * Math.sin(t * 3 + i * 1.7 + z)) * q; g.globalAlpha = lit * (.75 - i * .07); g.fillStyle = '#f6d58a'; g.fillRect(x + (34 + 5 * Math.sin(t * 2 + i)) * q - w / 2, y + (62 + i * 17) * q, w, 7 * q); } g.globalAlpha = 1;
  if (lit > 0) { halo(g, x, top + 30 * q, 130 * q * lit, .36 * lit); g.globalAlpha = .1 * lit; g.fillStyle = '#ffe3a0'; for (const r of [1, .62]) { g.beginPath(); for (let i = 0; i <= 24; i++) { const c = Math.cos(i * .2618) * .5 * r, e = on(side * .92 + c, z * (1 + Math.sin(i * .2618) * .17 * r)); if (Math.abs(side * .92 + c) > 1) e[0] = on(side, z)[0] + (e[1] - y) * (ROAD.ox + side * ROAD.hw) / ROAD.dh; g.lineTo(...e); } g.fill(); } g.globalAlpha = 1; }
  const steel = '#35566b'; box(-6, 40, 12, 196 * up, C.ink); box(2, 62, 3, 160 * up, steel); box(-10, 84, 20, 7, C.ink); box(-15, 222 * up, 30, 18, C.ink); box(-10, 214 * up, 20, 10, C.ink); box(-15, 222 * up, 30, 4, steel); const s = 1 + .22 * Math.sin(Math.PI * clamp(lit)); box(-24 * s, 2, 48 * s, 58 * s, C.ink); box(-16, 58, 32, 9, C.ink);
  box(-17 * s, 11, 34 * s, 40 * s, lit > .5 ? '#ffd27a' : '#3c6178'); if (lit > .5) { box(-12, 15, 24, 32, '#ffe9b4'); box(-6, 20 + Math.round(Math.sin(t * 7 + z * 5)) * 2, 12, 24, '#fffaea'); } box(-1.5, 11, 3, 40 * s, C.ink); box(-17 * s, 27, 34 * s, 3, C.ink); box(-32, -8, 64, 12, C.ink); box(-32, -8, 64, 3, steel); box(-20, -17, 40, 10, C.ink); box(-9, -26, 18, 10, C.ink); box(-3, -34, 6, 9, C.ink);
}
/** The long end of the scarf in the wind. */
function scarfEnd(g, x, y, u, t, wind) {
  const p = u / 2; for (let i = 0; i < 40; i++) { const f = i / 39, a = -5 - i / 2 * (.98 + .2 * wind), b = -33 + i / 2 * lerp(.62, .1, wind) + Math.sin(t * lerp(4, 9, wind) - i * .25) * (.2 + f * 2.8), n = i > 36 ? 4 : 8 - Math.floor(f * 2); for (let j = 0; j < n; j++) { if (i > 36 && j % 2) continue; g.fillStyle = j === 0 ? '#ffd899' : j > n - 3 ? '#c78a30' : i % 13 === 11 ? '#fff0cf' : '#f0b45b'; g.fillRect(Math.round(x / u) * u + Math.round(a * 2) * p, Math.round(y / u) * u + Math.round(b * 2 + j) * p, p * 1.7, p + .6); } }
}

/** He enters, strikes the road with his staff, and light runs to the horizon. The scroll position then takes him all the way along it:
 *  behind him the stones are checked, or left open where nothing could be checked. */
function hero(cv) {
  const root = cv.closest('[data-hero-root]'), hold = cv.parentElement, words = [...root.querySelectorAll('[data-say]')], pave = makeRoad(), START = 3.15; let go = 0, was = 0, pace = 0, ph = 0, struck = START, said = 0, ended = -9;
  let now = 0; hold.addEventListener('click', e => { if (!still && !e.target.closest('a, button') && now > START + 1) struck = now + .34; });
  const ground = () => cv.previousElementSibling;
  stage(cv, { land: makeLand({ cam: 420, sunx: 352, suny: 116 }), focus: () => innerWidth < 900 ? 1400 : 960, need: 1040, paint: (g, t, dt, view) => {
    now = t; const phone = innerWidth < 900, pinned = root.offsetHeight > hold.offsetHeight + 9, span = pinned ? root.offsetHeight - innerHeight : innerHeight * .8, aim = still ? 0 : clamp((scrollY - root.offsetTop) / span);
    go = Math.abs(aim - go) < .0004 ? aim : lerp(go, aim, 1 - Math.exp(-dt * 7)); const say = pinned && go > .5 ? 1 : 0; if (say !== said) { said = say; words.forEach((el, i) => el.toggleAttribute('data-off', i !== say)); }
    // The eye follows him a little. Both layers grow round the point where the road ends.
    const zoom = 1 + .13 * E.sine(go); for (const el of [cv, ground()]) { el.style.transformOrigin = view.at(ROAD.vx, ROAD.vy); el.style.transform = zoom > 1.0005 ? `scale(${zoom.toFixed(4)})` : ''; }
    flock(g, t + 74, 9, 60, 300, 980);
    const home = phone ? 1.5 : 1.19, enter = still ? 1 : E.cub(seg(t, 1.35, 1.5)), way = clamp((go - .03) / .87), z = lerp(home * .66, home, enter) * Math.pow(9.5 / home, way), hop = seg(t, struck - .34, .34), [x, y0] = on(0, z), size = 6.2 * 1.19 / z, y = y0 - Math.sin(Math.PI * hop) * 15 * size * (hop < 1 ? 1 : 0);
    const step = Math.abs(Math.log(z / (was || z))); was = z; pace = lerp(pace, step > .0006 ? 1 : 0, 1 - Math.exp(-dt * 12)); ph += step * 15;
    const since = t - struck, turn = since > 9 ? since % 9 : since, wave = since > 0 && turn < 1.5 ? 1.1 * Math.exp(turn / 1.4 * 3.4) : 0;
    pave(g, still ? 99 : t, view, way > .004 ? y0 + 6 / z : H, wave);
    const lamps = far => { for (let i = LAMPS.length - 1; i >= 0; i--) { const d = LAMPS[i]; if (d > z !== far) continue; const lit = still ? 1 : seg(t, START + Math.log(d / 1.1) / 3.4 * 1.4, .3), up = still ? 1 : spring(t - .9 - i * .13, 1.9, .6); for (const m of [-1, 1]) lantern(g, m, d, up, lit, t); } };
    lamps(true);
    // The mark stands between the menu and the water, whatever the shape of the window. It answers when the light arrives, and when he does.
    if (way >= 1 && ended < 0) ended = t; if (way < .97) ended = -9; const beat = b => b > 0 ? .11 * Math.exp(-4 * b) * Math.sin(b * 13) : 0, top = ROAD.vy + (view.top + 96 / view.unit - ROAD.vy) / zoom, room = 716 - top, s = phone ? 1.28 : clamp(room / 432, .4, 1.28), k = s * (1 + beat(t - struck - 1.25) + beat(ended > 0 ? t - ended : 0));
    emblem(g, t, 1408, phone ? 420 : top + 240 * s + (room - 432 * s) / 2, k);
    if (since > 0 && since < .8) for (const [d, c] of [[0, '#fffaea'], [.12, '#f0b45b']]) { const p = seg(since, d, .65); if (p <= 0 || p >= 1) continue; const r = E.out(p) * 1.15; g.globalAlpha = 1 - p; g.strokeStyle = c; g.lineWidth = 16 * (1 - p) / z; g.beginPath(); for (let i = 0; i <= 40; i++) g.lineTo(...on(.12 + Math.cos(i * .1571) * r, Math.max(.5, z + Math.sin(i * .1571) * r * .42))); g.stroke(); g.globalAlpha = 1; }
    if (since > 0 && since < .7) for (let i = 0; i < 16; i++) { const a = hash(i) * 6.28, v = 60 + hash(i + 30) * 150; g.globalAlpha = 1 - since / .7; g.fillStyle = i % 3 ? '#f0b45b' : '#fffaea'; g.fillRect(x + (60 + Math.cos(a) * v * since * 2) / z, y0 + (-Math.abs(Math.sin(a)) * v * 4 * since + 620 * since * since) / z, 9 / z, 9 / z); } g.globalAlpha = 1;
    if (enter > 0) { g.globalAlpha = .4; g.beginPath(); g.fillStyle = '#04202f'; const su = (x - ROAD.vx) * z; for (const [du, dz] of [[-9, 1.01], [-16, .93], [-30, .8], [-44, .74], [-26, .7], [-24, .62], [-4, .62], [-2, .7], [16, .74], [4, .8], [6, .93], [9, 1.01]]) { const Z = Math.max(.62, z * dz); g.lineTo(ROAD.vx + (su + du * 5.2) / Z, ROAD.vy + ROAD.dh / Z); } g.fill(); g.globalAlpha = 1; }
    if (enter > 0) { if (pace > .3) for (let i = 0; i < 5; i++) { const f = (ph * .32 + i / 5) % 1; g.globalAlpha = (1 - f) * .5 * pace; g.fillStyle = '#dcebf5'; g.fillRect(x - (30 + f * 110) / z, y0 - (4 + f * 40 * hash(i)) / z, 9 / z, 9 / z); } g.globalAlpha = 1; scarfEnd(g, x, y, size, t, .35 + .65 * Math.max(pace, hop < 1 && hop > 0 ? 1 : 0)); halo(g, x + (12.6 + Math.sin(ph) * 2.4 * pace) * size, y - 46 * size, 21 * size * (1 + .5 * Math.exp(-3 * Math.max(0, since))), since > 0 ? .45 : .2); traveller(g, x, y, ph, { u: size, scarf: '#f0b45b', tail: 0, moving: still ? 0 : pace }); }
    lamps(false);
  } });
}

/** The gap and its six bridges. The scroll position builds them, forwards and backwards; the scene follows it softly. */
const EDGE = [176, 300], SCARF = ['#8ea3b1', '#f0b45b', '#2f7dbd', '#4fd1a5', '#2f7dbd', '#b7b3f5'], TRIP = 6.7;
function crossing(root) {
  const cv = root.querySelector('canvas'), items = [...root.querySelectorAll('[data-stage]')], dots = [...root.querySelectorAll('[data-go]')];
  let st = 0, goal = 0, pos = 0, shown = 0, pace = 0, face = 1;
  const set = n => { if (n === st) return; st = n; items.forEach((el, i) => el.toggleAttribute('data-on', i === n)); dots.forEach((el, i) => el.setAttribute('aria-current', String(i === n))); };
  const view = stage(cv, { land: makeLand({ chasm: EDGE, sunx: 238, suny: 126 }), focus: () => innerWidth < 900 ? Math.round(lerp(950, 1250, shown)) : 950, need: 900, paint: (g, t, dt) => {
    pos = still || Math.abs(goal - pos) < .0005 ? goal : pos + (goal - pos) * (1 - Math.exp(-dt * 8)); set(Math.min(5, Math.floor(pos + .02)));
    const a = st ? clamp((pos - st + .02) / .62) * .78 : 1, was = shown; shown = E.sine(seg(pos, 5.72, .9)); const step = shown - was; pace = lerp(pace, Math.abs(step) > .0002 ? 1 : 0, 1 - Math.exp(-dt * 14)); if (Math.abs(step) > .0002) face = step < 0 ? -1 : 1;
    birds(g, t + 30, 6, C.ink, 400, 110);
    g.save(); g.globalAlpha = .2; for (let y = 0; y < 5; y++) { g.save(); g.beginPath(); g.rect(706, 926 + y * 24, 488, 13); g.clip(); g.translate(Math.sin(t * 3 + y) * 8, 1375); g.scale(1, -.5); structure(g, st, i => [0, clamp((a - i * .034) / .3)], t); g.restore(); } g.restore();
    bridge(g, st, a, t);
    paved(g, new Line([[-64, 806], [664, 806]]), 22, 0, 728, { pal: PAVE.dayblue, slab: 52 });
    if (st >= 5) paved(g, new Line([[1236, 806], [1984, 806]]), 22, 0, 748 * E.out(seg(a, .1, .6)), { pal: PAVE.dayviolet, slab: 52 });
    const on = shown > .985, fy = 640; g.fillStyle = C.ink; g.fillRect(1480, fy, 12, 162); for (const [r, c] of [[46, C.ink], [34, on ? C.mint : '#dfe6e2']]) { g.beginPath(); g.arc(1486, fy - 26, r, 0, 7); g.fillStyle = c; g.fill(); }
    if (on) { g.strokeStyle = C.ink; g.lineWidth = 9; g.lineCap = g.lineJoin = 'round'; g.beginPath(); g.moveTo(1469, fy - 26); g.lineTo(1481, fy - 13); g.lineTo(1504, fy - 41); g.stroke(); }
    traveller(g, lerp(600, 1390, shown), 798, shown * 38, { moving: still ? 0 : pace, scarf: SCARF[st], flip: face });
  } });
  const read = () => { const r = root.getBoundingClientRect(); goal = clamp(-r.top / Math.max(1, r.height - innerHeight)) * TRIP; if (still) view.redraw(); };
  dots.forEach((b, i) => b.addEventListener('click', () => { const r = root.getBoundingClientRect(); scrollTo({ top: scrollY + r.top + (r.height - innerHeight) * (i === 5 ? 6.65 : i + .75) / TRIP, behavior: still ? 'auto' : 'smooth' }); }));
  addEventListener('scroll', read, { passive: true }); addEventListener('resize', read); read(); pos = goal;
}

function shore(cv) {
  stage(cv, { land: makeLand({ cam: 300, sunx: 400, suny: 112 }), focus: () => innerWidth < 900 ? 1500 : 960, need: 1000, paint: (g, t) => { flock(g, t + 64, 7, 60, 260, 760); const x = lerp(1180, 1650, E.sine(seg(t, .3, 5))); traveller(g, x, 1036, t * 10, { u: 5, scarf: '#4fd1a5', moving: t < 5.1 && !still ? 1 : 0 }); } });
}

// ---- parts that are drawn once ----------------------------------------------------------------------------------------------
/** The road under the engines, and the traveller who walks along it to the chosen one. */
function road(box) {
  const cv = box.querySelector('[data-road]'), who = box.querySelector('[data-walker]'), tabs = [...box.querySelectorAll('[role=tab]')];
  const draw = () => { const w = cv.clientWidth, h = cv.clientHeight, k = Math.min(devicePixelRatio || 1, 2); if (!w || !h) return; cv.width = w * k; cv.height = h * k; const g = cv.getContext('2d'); g.scale(k, k);
    const up = h > w; paved(g, up ? new Line([[w / 2, 0], [w / 2, h]]) : new Line([[0, h / 2], [w, h / 2]]), up ? 14 : 26, 0, up ? h : w, { slab: up ? 40 : 64, pal: PAVE.dayblue }); };
  const u = 2, g = who.getContext('2d'); who.width = who.height = 56 * u; let x = null, goal = 0, ph = 0, before = 0, face = 1, running = false, stops = [], led = false;
  const show = moving => { g.clearRect(0, 0, 56 * u, 56 * u); traveller(g, 28 * u, 52 * u, ph, { u, moving, col: '#d5e2ec', scarf: '#f0b45b', face: '#0b1a25', flip: face }); who.style.transform = `translate3d(${x - 28 * u}px, 0, 0)`; };
  const walk = now => { const dt = Math.min(.05, (now - before) / 1000), d = goal - x; before = now; if (Math.abs(d) < 1) { x = goal; show(0); running = false; return; }
    const v = Math.min(Math.abs(d), clamp(Math.abs(d) * (led ? 9 : 3.2), 60, led ? 2400 : 760) * dt); face = d < 0 ? -1 : 1; x += face * v; ph += v / 11; show(1); requestAnimationFrame(walk); };
  const measure = () => { const l = box.getBoundingClientRect().left; stops = tabs.map(t => { const r = t.querySelector('.stop').getBoundingClientRect(); return r.left + r.width / 2 - l; }); };
  const head = (to, jump) => { goal = to; if (x === null || jump || still) { x = goal; show(0); return; } if (!running) { running = true; before = performance.now(); requestAnimationFrame(walk); } };
  const chosen = () => stops[tabs.findIndex(e => e.getAttribute('aria-selected') === 'true')], all = box.closest('[data-tabs]');
  new ResizeObserver(() => { draw(); measure(); led = false; head(chosen(), true); }).observe(cv);
  // Led by the scroll position he walks between the stops and rests at each; otherwise he goes to the one that was chosen.
  all.addEventListener('scrub', e => { if (!stops.length) return; led = true; const f = clamp(e.detail, 0, stops.length - 1), i = Math.min(stops.length - 2, Math.floor(f)); head(lerp(stops[i], stops[i + 1], E.sine((f - i - .18) / .64)), false); });
  all.addEventListener('pick', () => { if (!led && stops.length) head(chosen(), false); });
}

const block = () => innerWidth < 700 ? 2 : 4;
/** The shore in front of a scene: grass in the colour of the next section. */
function shoreline(cv) {
  const draw = () => { const w = Math.ceil(cv.clientWidth / block()), h = Math.ceil(cv.clientHeight / block()); if (!w) return; cv.width = w; cv.height = h; const g = cv.getContext('2d'); g.fillStyle = getComputedStyle(cv).color;
    for (let x = 0; x < w; x++) { const r = hash(x + 3), l = 2 + Math.floor(noise(x * .045) * 3 + r * r * (h - 4) * (.45 + .55 * noise(x * .021 + 9))); g.fillRect(x, h - l, 1, l); } };
  new ResizeObserver(draw).observe(cv);
  new MutationObserver(draw).observe(document.body, { attributes: true, attributeFilter: ['data-md-color-scheme'] });   // the documentation has a light theme
}
/** The night above a scene thins out into its sky, point by point. */
function dusk(cv) {
  const draw = () => { const w = Math.ceil(cv.clientWidth / block()), h = Math.ceil(cv.clientHeight / block()); if (!w) return; cv.width = w; cv.height = h; const g = cv.getContext('2d'); g.fillStyle = SKY;
    for (let y = 0; y < h; y++) { const p = E.sine((y + .5) / h); for (let x = 0; x < w; x++) if (BAYER[y & 7][x & 7] < p) g.fillRect(x, y, 1, 1); } };
  new ResizeObserver(draw).observe(cv);
}

const each = (sel, f) => document.querySelectorAll(sel).forEach(f);
each('[data-hero]', hero); each('[data-crossing]', crossing); each('[data-shore]', shore); each('[data-roadside]', road); each('[data-shoreline]', shoreline); each('[data-dusk]', dusk);
})();
