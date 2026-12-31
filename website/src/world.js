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
const spr = canvas(56, 56), sg = spr.getContext('2d', { willReadFrequently: true });
function traveller(g, x, y, ph, { u = 4, moving = 1, col = C.ink, scarf = '#2f7dbd', face = '#e9d3b0', flip = 1 } = {}) {
  sg.clearRect(0, 0, 56, 56); sg.save(); sg.translate(28, 52); const st = Math.sin(ph) * moving, bob = Math.abs(Math.cos(ph)) * 1.4 * moving;
  sg.strokeStyle = col; sg.lineWidth = 3.4; sg.lineCap = 'round';
  for (const m of [-1, 1]) { const a = st * m, lift = Math.max(0, Math.cos(ph) * m) * 3 * moving; sg.beginPath(); sg.moveTo(0, -15 - bob); sg.lineTo(a * 3.6 + 1, -8 - lift * .4); sg.lineTo(a * 7, -1.5 - lift); sg.lineTo(a * 7 + 2.4, -1.5 - lift); sg.stroke(); }
  sg.translate(0, -bob); sg.fillStyle = col; sg.beginPath(); sg.moveTo(-5, -33); sg.lineTo(5, -33); sg.lineTo(8 - st, -12); sg.lineTo(-9 - st * 2, -11); sg.fill();
  sg.fillStyle = face; sg.beginPath(); sg.arc(1.6, -37, 4.2, 0, 7); sg.fill();
  sg.fillStyle = col; sg.beginPath(); sg.ellipse(1, -40, 9.5, 2.2, 0, 0, 7); sg.fill(); sg.beginPath(); sg.moveTo(-4.5, -40); sg.lineTo(1, -48); sg.lineTo(6, -40); sg.fill();
  sg.fillStyle = scarf; sg.fillRect(-5, -34, 11, 3.6); sg.beginPath(); sg.moveTo(-4, -34); sg.lineTo(-13 - st, -31 + Math.sin(ph * 1.3) * 2.4); sg.lineTo(-12 - st, -27 + Math.sin(ph * 1.3 + 1) * 2.4); sg.lineTo(-4, -30); sg.fill();
  sg.strokeStyle = col; sg.lineWidth = 1.7; sg.beginPath(); sg.moveTo(12 + st * 2.4, -37); sg.lineTo(10 + st * 5, 0 + bob); sg.stroke(); sg.lineWidth = 3; sg.beginPath(); sg.moveTo(3, -28); sg.lineTo(11 + st * 2.6, -24); sg.stroke(); sg.restore();
  const d = sg.getImageData(0, 0, 56, 56); for (let i = 3; i < d.data.length; i += 4) d.data[i] = d.data[i] > 118 ? 255 : 0; sg.putImageData(d, 0, 0);
  g.save(); g.imageSmoothingEnabled = false; g.translate(Math.round(x / u) * u, Math.round(y / u) * u); g.scale(flip, 1); g.drawImage(spr, -28 * u, -52 * u, 56 * u, 56 * u); g.restore();
}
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
function causeway(g, t, { vx = 1272, vy = 742, ox = -640, hw = 350, dh = 345, sc = t * .55 } = {}) {                            // a paved road to the horizon; then a light runs all the way back along it
  const P = (u, z) => [vx + (ox + u * hw) / z, vy + dh / z], far = lerp(H + 10, vy + 5, E.io(seg(t, .12, 1.35))), back = lerp(vy - 20, H + 100, E.in(seg(t, 1.75, 1.0)) * .55 + .45 * seg(t, 1.75, 1.0)), pal = PAVE.dayblue;
  const poly = (p, c) => { g.fillStyle = c; g.beginPath(); p.forEach(q => g.lineTo(...q)); g.fill(); };
  g.save(); g.beginPath(); g.rect(0, far, W, H - far); g.clip(); poly([P(-1.07, .9), P(1.07, .9), P(1.07, 80), P(-1.07, 80)], '#08304f');
  for (let k = 70; k >= -2; k--) { const n = k + Math.floor(sc), z0 = .9 + (k - sc % 1) * .34, z1 = z0 + .34; if (z1 < .9) continue; const a = Math.max(.88, z0 + .02), b = z1 - .02, off = n % 2 ? .25 : 0;
    for (let c = -1; c < 4; c++) { const u0 = Math.max(-1, -1 + (c + off * 2) * .5 + .018), u1 = Math.min(1, -1 + (c + 1 + off * 2) * .5 - .018); if (u1 <= u0) continue; const y = P(0, (a + b) / 2)[1], hit = t > 1.75 ? Math.exp(-(((y - back) / (14 + (y - vy) * .22)) ** 2)) : 0, h = hash2(n, c); poly([P(u0, a), P(u1, a), P(u1, b), P(u0, b)], mix(h < .3 ? mix(pal[1], pal[2], .5) : h > .72 ? mix(pal[1], pal[0], .5) : pal[1], '#e9fff6', hit)); } }
  g.restore();
}
// One land for each scene. Sky and hills stand still, so after the first picture only the rows of the lake are drawn again.
function makeLand({ cam = 0, chasm = null, horizon = 176, sunx = 318, suny = 118, ground = 200 } = {}) {
  const land = canvas(LW, LH), lg = land.getContext('2d'), img = lg.createImageData(LW, LH), px = new Uint32Array(img.data.buffer), hs = [];
  let last = -1;
  return (g, t) => {
  const tq = Math.floor(t * 10) / 10;
  if (tq !== last) {
    const first = last < 0, top = first ? 0 : horizon + 9; last = tq; const D = DAY, F = [.06, .16, .34, .6], base = [horizon - 8, horizon - 2, horizon + 4, horizon + 12], amp = [52, 44, 34, 22], fr = [.012, .017, .024, .034];
    if (first) for (let k = 0; k < 4; k++) { const a = new Float32Array(LW); for (let x = 0; x < LW; x++) { const X = (x + cam * F[k] + 400 * k) * fr[k]; a[x] = base[k] - amp[k] * Math.pow(fbm(X), 1.35) * (k === 1 ? 1.3 : 1) - (k === 0 ? 14 * Math.exp(-(((x + cam * .06) - 330) ** 2) / 5200) : 0); } hs.push(a); }
    for (let x = 0; x < LW; x++) {
      const wx = x + cam; let gy = 1e9, edge = 99;
      if (chasm) { const l = chasm[0], r = chasm[1]; if (wx < l) { gy = ground; edge = l - wx; } else if (wx > r) { gy = ground; edge = wx - r; } }
      for (let y = top; y < LH; y++) {
        const b = BAYER[y & 7][x & 7]; let c;
        const dx = x - sunx, dy = y - suny, dd = Math.sqrt(dx * dx + dy * dy);
        if (dd < 17) c = D.sun; else { const v = (1 - y / horizon) * 1.05 + .13 - .42 * Math.exp(-dd / 46) - .12 * Math.exp(-dd / 130); c = D.sky[clamp(Math.floor(clamp(v) * 6 + b), 0, 6)]; }
        for (let k = 0; k < 4; k++) if (y > hs[k][x]) { const d = y - hs[k][x], v = 1.75 - d / (13 + k * 6); let q = clamp(Math.floor(v + b), 0, 2); if (k > 0 && Math.floor(d) % (8 + k * 2) === 0 && d > 3 && b < .75) q = Math.max(0, q - 1); c = D.ridge[k][q]; }
        if (y > horizon + 8) {                                        // lake
          const d = (y - horizon - 8) / (LH - horizon - 8), w = Math.sin(y * 1.9 + Math.sin(x * .06 + tq * 1.3 + y) * 2.2 + tq * 2.1), glint = Math.exp(-(((x - sunx) / (9 + d * 40)) ** 2)) * (.5 + .5 * w);
          let v = 1.5 + d * 3.6 + w * .42 - glint * 2.6; c = D.water[clamp(Math.floor(v + b), 0, 5)];
        }
        if (gy < 1e9) {                                               // cliffs
          const dep = y - gy, rough = 5 * fbm((y + (wx > 260 ? 400 : 0)) * .09) + dep * .06 - 3; 
          if (dep >= 0 && edge > rough) { let v = .6 + dep / 26 + (edge - rough < 5 ? -.7 : 0) + (fbm(wx * .05 + 7) - .5); if ((Math.floor(dep + fbm(wx * .03) * 16)) % 11 === 0) v -= .8; c = D.rock[clamp(Math.floor(v + b), 0, 3)]; if (dep < 2) c = D.grass[3]; }
        } 
        px[y * LW + x] = c;
      }
      const near = chasm ? (gy < 1e9 && edge > 1 ? gy : 0) : LH;    // grass
      if (near) for (let k = 0; k < (chasm ? 1 : 3); k++) { const h1 = hash2(Math.floor(wx * (1 + k * .13)), k), len = (chasm ? 7 : 26 - k * 7) * h1 * h1, sway = Math.round(Math.sin(tq * 1.7 + wx * .05 + k) * len * .1); for (let j = 0; j < len; j++) { const yy = near - 1 - j, xx = x + Math.round(sway * (j / len) ** 2); if (xx >= 0 && xx < LW && yy >= 0) px[yy * LW + xx] = D.grass[chasm ? (j > len - 2 ? 3 : 2) : clamp((j > len - 3 ? 1 : 0) + (2 - k), 0, 3)]; } }
    }
    lg.putImageData(img, 0, 0);
  }
  g.imageSmoothingEnabled = false; g.drawImage(land, 0, 0, W, H); g.imageSmoothingEnabled = true;
  };
}


// ---- scenes ----------------------------------------------------------------------------------------------------------------
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const SKY = '#6d95ab';

/** A canvas that covers its box with the 1920 x 1080 scene. On a narrow box at least `need` units stay visible: the scene then
 *  stands at the bottom, and the sky goes on above it. */
function stage(cv, { focus, need, paint, fps = 30 }) {
  const g = cv.getContext('2d'); let seen = false, t0 = null, before = 0, w = 0, h = 0, k = 1;
  const fit = () => { const r = cv.getBoundingClientRect(); w = r.width; h = r.height; k = Math.min(devicePixelRatio || 1, 1.5); cv.width = Math.round(w * k); cv.height = Math.round(h * k); };
  const draw = now => {
    if (!w || !h) return; if (t0 === null) t0 = now; const t = still ? 20 : (now - t0) / 1000;
    let s = Math.max(w / W, h / H); if (w / s < need) s = w / need;
    const x = clamp(w / 2 - focus() * s, w - W * s, 0), y = h - H * s;
    g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = SKY; g.fillRect(0, 0, cv.width, cv.height); g.setTransform(k * s, 0, 0, k * s, k * x, k * y); g.save(); paint(g, t); g.restore();
  };
  const loop = now => { if (!seen) return; if (now - before > 1000 / fps - 4) { before = now; draw(now); } requestAnimationFrame(loop); };
  fit(); addEventListener('resize', () => { fit(); draw(performance.now()); });
  new IntersectionObserver(([e]) => { const was = seen; seen = e.isIntersecting && !still; if (e.isIntersecting && still) draw(0); if (seen && !was) requestAnimationFrame(loop); }).observe(cv);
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
const roadTime = t => t < 1.75 ? t : 1.75 + ((t - 1.75) % 9);      // laid once; then a light runs back along it every nine seconds

function hero(cv) {
  const land = makeLand({ cam: 420, sunx: 352, suny: 116 });
  stage(cv, { focus: () => innerWidth < 900 ? 1400 : 960, need: 1040, paint: (g, t) => {
    land(g, t + 70); flock(g, t + 74, 9, 60, 300, 980);
    const r = roadTime(t); g.save(); causewayStill(g, r); g.restore();
    emblem(g, t, 1408, 420, 1.28);
    const w = seg(t, .2, 5), x = lerp(innerWidth < 900 ? 860 : -80, innerWidth < 900 ? 1080 : 640, E.sine(w)); traveller(g, x, 1040, t * 10, { u: 5, scarf: '#f0b45b', moving: w < .97 && !still ? 1 : 0 });
  } });
}
// The road of the film moves under the eye. Here the eye stands still, so the stones do too.
function causewayStill(g, r) { causeway(g, r, { vx: 1408, vy: 742, ox: -560, hw: 330, dh: 345, sc: 0 }); }

/** The gap and its six bridges. The page's scroll position chooses the bridge. */
const EDGE = [176, 300], SCARF = ['#8ea3b1', '#f0b45b', '#2f7dbd', '#4fd1a5', '#2f7dbd', '#b7b3f5'];
function crossing(root) {
  const cv = root.querySelector('canvas'), items = [...root.querySelectorAll('[data-stage]')], dots = [...root.querySelectorAll('[data-go]')], land = makeLand({ chasm: EDGE, sunx: 238, suny: 126 });
  let st = 0, since = -9, clock = 0, walk = 0, shown = 0;
  const set = n => { if (n === st) return; st = n; since = clock; items.forEach((el, i) => el.toggleAttribute('data-on', i === n)); dots.forEach((el, i) => el.setAttribute('aria-current', String(i === n))); };
  const view = stage(cv, { focus: () => innerWidth < 900 ? lerp(950, 1250, shown) : 950, need: 900, paint: (g, t) => {
    clock = t; const a = still ? 9 : t - since; land(g, t + 20); birds(g, t + 30, 6, C.ink, 400, 110);
    g.save(); g.globalAlpha = .2; for (let y = 0; y < 5; y++) { g.save(); g.beginPath(); g.rect(706, 926 + y * 24, 488, 13); g.clip(); g.translate(Math.sin(t * 3 + y) * 8, 1375); g.scale(1, -.5); structure(g, st, i => [0, clamp((a - i * .034) / .3)], t); g.restore(); } g.restore();
    bridge(g, st, a, t);
    paved(g, new Line([[-64, 806], [664, 806]]), 22, 0, 728, { pal: PAVE.dayblue, slab: 52 });
    if (st >= 5) paved(g, new Line([[1236, 806], [1984, 806]]), 22, 0, 748 * E.out(seg(a, .15, 1)), { pal: PAVE.dayviolet, slab: 52 });
    const on = walk > .97 ? 1 : 0, fy = 640; g.fillStyle = C.ink; g.fillRect(1480, fy, 12, 162); for (const [r, c] of [[46, C.ink], [34, on ? C.mint : '#dfe6e2']]) { g.beginPath(); g.arc(1486, fy - 26, r, 0, 7); g.fillStyle = c; g.fill(); }
    if (on) { g.strokeStyle = C.ink; g.lineWidth = 9; g.lineCap = g.lineJoin = 'round'; g.beginPath(); g.moveTo(1469, fy - 26); g.lineTo(1481, fy - 13); g.lineTo(1504, fy - 41); g.stroke(); }
    const goal = st === 5 ? walk : 0, d = goal - shown; shown = still ? goal : shown + clamp(d, -.022, .022); const moving = Math.abs(d) > .002;
    traveller(g, lerp(600, 1390, shown), 798, t * 10, { moving: moving && !still ? 1 : 0, scarf: SCARF[st], flip: d < -.002 ? -1 : 1 });
  } });
  const scroll = () => { const r = root.getBoundingClientRect(), p = clamp(-r.top / Math.max(1, r.height - innerHeight)); set(Math.min(5, Math.floor(p * 7))); walk = p > 5.6 / 7 ? 1 : 0; if (still) view.redraw(); };
  dots.forEach((b, i) => b.addEventListener('click', () => { const r = root.getBoundingClientRect(); scrollTo({ top: scrollY + r.top + (r.height - innerHeight) * (i + .45) / 7, behavior: still ? 'auto' : 'smooth' }); }));
  addEventListener('scroll', scroll, { passive: true }); addEventListener('resize', scroll); scroll();
}

function shore(cv) {
  const land = makeLand({ cam: 300, sunx: 400, suny: 112 });
  stage(cv, { focus: () => innerWidth < 900 ? 1500 : 960, need: 1000, fps: 24, paint: (g, t) => { land(g, t + 60); flock(g, t + 64, 7, 60, 260, 760); const x = lerp(1180, 1650, E.sine(seg(t, .3, 5))); traveller(g, x, 1040, t * 10, { u: 5, scarf: '#4fd1a5', moving: t < 5.1 && !still ? 1 : 0 }); } });
}

// ---- parts that are drawn once ----------------------------------------------------------------------------------------------
/** A picture box laid in stones. */
function frame(box) {
  const cv = document.createElement('canvas'), pad = 26; cv.setAttribute('aria-hidden', 'true'); cv.className = 'stones'; box.append(cv);
  const draw = () => {
    const w = box.clientWidth, h = box.clientHeight, k = Math.min(devicePixelRatio || 1, 2), th = w < 600 ? 11 : 17; if (!w || !h) return;
    cv.width = (w + pad * 2) * k; cv.height = (h + pad * 2) * k; const g = cv.getContext('2d'); g.scale(k, k); g.translate(pad, pad);
    const o = th / 2 - 1, P = [[-o, -o], [w + o, -o], [w + o, h + o], [-o, h + o]];
    [1, 3, 0, 2].forEach(c => { const a = P[c], b = P[(c + 1) % 4], d = c % 2 ? [0, Math.sign(b[1] - a[1])] : [Math.sign(b[0] - a[0]), 0], e = c % 2 ? 0 : th / 2 + 1; paved(g, new Line([[a[0] - d[0] * e, a[1] - d[1] * e], [b[0] + d[0] * e, b[1] + d[1] * e]]), th, 0, Math.hypot(b[0] - a[0], b[1] - a[1]) + 2 * e, { pal: PAVE.dayblue, slab: w < 600 ? 26 : 40, seed: c }); });
    g.clearRect(0, 0, w, h);
    for (let i = 0; i * 74 < w - 30; i++) { if (hash(i + w) < .4) continue; const x = i * 74 + hash(i) * 40, n = 3 + Math.floor(hash(i * 3) * 3); for (let j = 0; j < n; j++) { const l = 1 + Math.floor(hash2(i, j) * 4); for (let q = 0; q < l; q++) { g.fillStyle = q > l - 2 ? C.blue : '#2f7dbd'; g.fillRect(Math.round(x + j * 4), -th - 2 - q * 3, 3, 3); } } }
  };
  new ResizeObserver(draw).observe(box);
}

/** The road under the engines. */
function road(cv) {
  const draw = () => { const w = cv.clientWidth, h = cv.clientHeight, k = Math.min(devicePixelRatio || 1, 2); if (!w || !h) return; cv.width = w * k; cv.height = h * k; const g = cv.getContext('2d'); g.scale(k, k);
    const up = h > w, L = up ? new Line([[w / 2, 0], [w / 2, h]]) : new Line([[0, h / 2], [w, h / 2]]); paved(g, L, up ? 22 : 44, 0, L.len, { slab: up ? 40 : 62, grass: up ? 2 : 4, t: 1 }); };
  new ResizeObserver(draw).observe(cv);
}

/** The edge between two sections: blocks of the next one appear, some still in the colours of the path. */
function blocks(cv) {
  const draw = () => { const w = cv.clientWidth, h = cv.clientHeight, u = w < 700 ? 18 : 28, g = cv.getContext('2d'); if (!w) return; cv.width = w; cv.height = h; const to = getComputedStyle(cv).color, rows = Math.ceil(h / u);
    for (let i = 0; i * u < w; i++) for (let j = 0; j < rows; j++) { const p = (j + 1) / rows, r = hash2(i + 3, j + 11); if (r > p * 1.12) continue; const late = r > p * .84 && j < rows - 1, s = late ? u * (.35 + .6 * hash2(j, i)) : u + .5; g.fillStyle = late ? [C.blue, '#3d7fb8', '#1c4469', C.cream][Math.floor(hash2(j * 5, i) * 4)] : to; g.fillRect(i * u + (late ? (u - s) / 2 : 0), j * u + (late ? (u - s) / 2 : 0), s, s); } };
  new ResizeObserver(draw).observe(cv);
}

const each = (sel, f) => document.querySelectorAll(sel).forEach(f);
each('[data-hero]', hero); each('[data-crossing]', crossing); each('[data-shore]', shore); each('[data-stones]', frame); each('[data-road]', road); each('[data-blocks]', blocks);
})();
