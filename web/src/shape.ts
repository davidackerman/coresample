// "Shape only": a box described by the outline of the main thing in it, filled in, and nothing
// else. The box is split in two by brightness (and, in colour, by red against blue and by green
// against the rest), the connected piece that stands out most from what surrounds it and does
// not touch the box's edge is taken (so the edge of the box can never be part of a shape), and
// its silhouette is scaled to fit a small square. Two boxes then match when their silhouettes
// overlap, whatever the colour, the texture, the size in the box or which side is bright.
// No model: a few hundred microseconds a box.
import type { Patch } from "./embedder.ts";

export const SHAPE_N = 24;  // the silhouette's side; the feature is SHAPE_N * SHAPE_N long
export const SHAPE_TURN = 15;  // "any rotation": the query turned in steps of this many degrees
const DENT = 1;  // how much a dent counts against a fill
const LOCAL = 0.5;  // tileShapes: a plane of brightness less its local average, over this many largest-shape sides each way
// whole tiles: split at Otsu and a little to either side; a shape must stand out by this much (of 255) from the band around it
// (measured on a Kalahari block: a real L went from rank 129 of 42,836 shapes to 9 of 6,803 with contrast 50; the rest were smudges)
const TILE_SPLITS = [-14, 0, 14], TILE_CONTRAST = 40;
const W = 64;               // the box is looked at at W x W
const MIN_SIDE = 12, MIN_AREA = 40, MIN_FILL = 0.12, MIN_CONTRAST = 8;

/** The box at W x W as the planes it is split by: brightness; in colour also red minus blue and
 * green minus the others (water, plants and bare ground part on those more than on brightness). */
function planes(p: Patch): Float32Array[] {
  const s = p.size, C = p.channels, k = s / W, n = C >= 3 ? 3 : 1;
  const out = Array.from({ length: n }, () => new Float32Array(W * W));
  for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) {
    // the mean of the source pixels under this one (a box wider than W), or the nearest
    const y0 = Math.floor(y * k), y1 = Math.max(y0 + 1, Math.floor((y + 1) * k)), x0 = Math.floor(x * k), x1 = Math.max(x0 + 1, Math.floor((x + 1) * k));
    let r = 0, g = 0, b = 0, m = 0;
    for (let v = y0; v < y1 && v < s; v++) for (let u = x0; u < x1 && u < s; u++) {
      const i = (v * s + u) * C;
      r += p.data[i]; g += C >= 3 ? p.data[i + 1] : p.data[i]; b += C >= 3 ? p.data[i + 2] : p.data[i]; m++;
    }
    r /= m; g /= m; b /= m;
    const o = y * W + x;
    out[0][o] = 0.299 * r + 0.587 * g + 0.114 * b;
    if (n === 3) { out[1][o] = r - b; out[2][o] = 2 * g - r - b; }
  }
  return out;
}

/** Otsu's threshold of a plane (64 bins over its range); NaN when it is flat. */
function otsu(f: Float32Array): number {
  let lo = Infinity, hi = -Infinity;
  for (const v of f) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (!(hi - lo > 1e-6)) return NaN;
  const B = 64, h = new Float64Array(B), k = (B - 1e-9) / (hi - lo);
  for (const v of f) h[Math.floor((v - lo) * k)]++;
  let sum = 0;
  for (let i = 0; i < B; i++) sum += i * h[i];
  let w = 0, mu = 0, best = -1, at = 0;
  for (let i = 0; i < B - 1; i++) {
    w += h[i]; mu += i * h[i];
    const w1 = f.length - w;
    if (!w || !w1) continue;
    const d = mu / w - (sum - mu) / w1, v = w * w1 * d * d;
    if (v > best) { best = v; at = i; }
  }
  return lo + (at + 1) / k;
}

interface Blob { lab: Int32Array; w: number; id: number; c: number; x0: number; y0: number; x1: number; y1: number; area: number; q: number }

/** The connected pieces (4-neighbours) of both sides of a split of a w x h plane that could be a
 * shape: off the plane's edge, their longer side within minSide..maxSide, not a thread; `q`: how
 * much each stands out from the band around it, for choosing among them. */
function blobs(f: Float32Array, w: number, h: number, t: number, out: Blob[], minSide: number, maxSide: number, scale: number) {
  const lab = new Int32Array(w * h), stack = new Int32Array(w * h);
  let next = 0;
  for (let s = 0; s < w * h; s++) {
    if (lab[s]) continue;
    const side = f[s] > t, id = ++next;
    let n = 0, top = 0, x0 = w, y0 = h, x1 = -1, y1 = -1, sumIn = 0;
    stack[top++] = s; lab[s] = id;
    while (top) {
      const i = stack[--top], x = i % w, y = (i - x) / w;
      n++; sumIn += f[i];
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      if (x > 0 && !lab[i - 1] && f[i - 1] > t === side) { lab[i - 1] = id; stack[top++] = i - 1; }
      if (x < w - 1 && !lab[i + 1] && f[i + 1] > t === side) { lab[i + 1] = id; stack[top++] = i + 1; }
      if (y > 0 && !lab[i - w] && f[i - w] > t === side) { lab[i - w] = id; stack[top++] = i - w; }
      if (y < h - 1 && !lab[i + w] && f[i + w] > t === side) { lab[i + w] = id; stack[top++] = i + w; }
    }
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1, big = Math.max(bw, bh);
    if (x0 === 0 || y0 === 0 || x1 === w - 1 || y1 === h - 1 || big < minSide || big > maxSide || n < MIN_AREA || n < MIN_FILL * bw * bh) continue;
    // against the band of other pixels within 2 of it
    let sumOut = 0, m = 0;
    for (let y = Math.max(0, y0 - 2); y <= Math.min(h - 1, y1 + 2); y++) for (let x = Math.max(0, x0 - 2); x <= Math.min(w - 1, x1 + 2); x++) {
      const i = y * w + x;
      if (lab[i] === id) continue;
      let near = false;
      for (let dy = -2; dy <= 2 && !near; dy++) for (let dx = -2; dx <= 2; dx++) {
        const yy = y + dy, xx = x + dx;
        if (yy >= 0 && yy < h && xx >= 0 && xx < w && lab[yy * w + xx] === id) { near = true; break; }
      }
      if (near) { sumOut += f[i]; m++; }
    }
    if (!m) continue;
    const contrast = Math.abs(sumIn / n - sumOut / m);
    if (contrast < MIN_CONTRAST) continue;
    out.push({ lab, w, id, c: contrast, x0, y0, x1, y1, area: n, q: contrast * Math.sqrt(big / scale) });
  }
}

/** A blob's silhouette: SHAPE_N x SHAPE_N, 1 inside (scaled, its proportions kept, to fit with a
 * pixel to spare). `turn`: turned that many degrees clockwise first (about its middle, fitted again). */
function fit(b: Blob, turn = 0): Uint8Array {
  const N = SHAPE_N, m = new Uint8Array(N * N), th = (turn * Math.PI) / 180, c = Math.cos(th), s = Math.sin(th), w = b.w, h = b.lab.length / w;
  const cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2;
  let x0 = b.x0 - cx, x1 = b.x1 - cx, y0 = b.y0 - cy, y1 = b.y1 - cy;  // the turned shape's own bounds (as it lies when not turned)
  if (turn) {
    x0 = y0 = Infinity; x1 = y1 = -Infinity;
    for (let y = b.y0; y <= b.y1; y++) for (let x = b.x0; x <= b.x1; x++) {
      if (b.lab[y * w + x] !== b.id) continue;
      const dx = x - cx, dy = y - cy, u = dx * c - dy * s, v = dx * s + dy * c;
      if (u < x0) x0 = u; if (u > x1) x1 = u; if (v < y0) y0 = v; if (v > y1) y1 = v;
    }
  }
  const k = Math.max(x1 - x0 + 1, y1 - y0 + 1) / (N - 2), mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const u = mx + (i - (N - 1) / 2) * k, v = my + (j - (N - 1) / 2) * k;  // in the turned shape; back to the plane:
    const x = Math.round(cx + u * c + v * s), y = Math.round(cy - u * s + v * c);
    if (x >= 0 && x < w && y >= 0 && y < h && b.lab[y * w + x] === b.id) m[j * N + i] = 1;
  }
  return m;
}

/** The silhouette of the main shape in the box, or null when nothing in the box is one.
 * `turn`: the shape turned that many degrees clockwise first. */
export function silhouette(p: Patch, turn = 0): Uint8Array | null {
  const found: Blob[] = [];
  for (const f of planes(p)) { const t = otsu(f); if (!Number.isNaN(t)) blobs(f, W, W, t, found, MIN_SIDE, W, W); }
  if (!found.length) return null;
  return fit(found.reduce((a, c) => (c.q > a.q ? c : a)), turn);
}

/** The inside of the convex hull of a silhouette (the rubber band around it), as a mask. */
function hullOf(m: Uint8Array): Uint8Array {
  const N = SHAPE_N, pts: [number, number][] = [];
  for (let y = 0; y < N; y++) {  // each row's two ends are enough
    let a = -1, b = -1;
    for (let x = 0; x < N; x++) if (m[y * N + x]) { if (a < 0) a = x; b = x; }
    if (a >= 0) { pts.push([a, y]); if (b !== a) pts.push([b, y]); }
  }
  const out = new Uint8Array(N * N);
  if (pts.length < 3) { out.set(m); return out; }
  pts.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  const cross = (o: [number, number], a: [number, number], b: [number, number]) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const half = (ps: [number, number][]) => { const h: [number, number][] = []; for (const p of ps) { while (h.length >= 2 && cross(h[h.length - 2], h[h.length - 1], p) <= 0) h.pop(); h.push(p); } h.pop(); return h; };
  const hull = [...half(pts), ...half([...pts].reverse())];
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    let inside = true;
    for (let i = 0; i < hull.length && inside; i++) if (cross(hull[i], hull[(i + 1) % hull.length], [x, y]) < -1e-9) inside = false;
    if (inside || m[y * N + x]) out[y * N + x] = 1;
  }
  return out;
}

/** A silhouette as a feature: +1 inside the shape, -DENT in its dents (inside the rubber band
 * around it but not in the shape: an H's two notches, an O's hole, an L's missing corner), 0
 * outside; softened by a pixel (so near misses still count), unit length. Two shapes then match
 * when their fills and their dents both agree, and a shape that fills where the other is dented
 * loses for it: a plain lump, which has no dents, is not an H. */
function featureOf(m: Uint8Array): Float32Array {
  const N = SHAPE_N, e = new Float32Array(N * N), v = new Float32Array(N * N), hull = hullOf(m);
  for (let i = 0; i < N * N; i++) v[i] = m[i] ? 1 : hull[i] ? -DENT : 0;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    let s = 0, c = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const yy = y + dy, xx = x + dx;
      if (yy >= 0 && yy < N && xx >= 0 && xx < N) { s += v[yy * N + xx]; c++; }
    }
    e[y * N + x] = s / c;
  }
  let q = 0;
  for (let i = 0; i < N * N; i++) q += e[i] * e[i];
  q = Math.sqrt(q) || 1;
  for (let i = 0; i < N * N; i++) e[i] /= q;
  return e;
}

/** `f` less its own average over the (2r+1)-square around each pixel: what stands out from its
 * surroundings, whatever the tone of the tile as a whole (a threshold of its own for every place). */
function local(f: Float32Array, w: number, h: number, r: number): Float32Array {
  const I = new Float64Array((w + 1) * (h + 1)), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) { let row = 0; for (let x = 0; x < w; x++) { row += f[y * w + x]; I[(y + 1) * (w + 1) + x + 1] = I[y * (w + 1) + x + 1] + row; } }
  for (let y = 0; y < h; y++) {
    const ya = Math.max(0, y - r), yb = Math.min(h, y + r + 1);
    for (let x = 0; x < w; x++) {
      const xa = Math.max(0, x - r), xb = Math.min(w, x + r + 1);
      out[y * w + x] = f[y * w + x] - (I[yb * (w + 1) + xb] - I[ya * (w + 1) + xb] - I[yb * (w + 1) + xa] + I[ya * (w + 1) + xa]) / ((yb - ya) * (xb - xa));
    }
  }
  return out;
}
/** Every shape in a whole tile (w x h pixels, C channels, as read): the tile is split by
 * brightness, in colour by its two colour contrasts, and by brightness less its local average,
 * and each connected piece standing clear of the tile's edge with its longer side within
 * minSide..maxSide is one: where its middle is, its longer side and its feature. So a shape is a
 * real thing in the picture (a lake, an island, a field) at its own size, not whatever lump a
 * box happened to hold. The same piece found on two planes is given once (the one that stands
 * out more). */
export function tileShapes(data: Float32Array, w: number, h: number, C: number, minSide: number, maxSide: number, splits = TILE_SPLITS, minContrast = TILE_CONTRAST): { x: number; y: number; side: number; c: number; e: Float32Array }[] {
  const n = C >= 3 ? 3 : 1, fs = Array.from({ length: n }, () => new Float32Array(w * h));
  for (let i = 0; i < w * h; i++) {
    const r = data[i * C], g = C >= 3 ? data[i * C + 1] : r, b = C >= 3 ? data[i * C + 2] : r;
    fs[0][i] = 0.299 * r + 0.587 * g + 0.114 * b;
    if (n === 3) { fs[1][i] = r - b; fs[2][i] = 2 * g - r - b; }
  }
  fs.push(local(fs[0], w, h, Math.round(LOCAL * maxSide)) as Float32Array<ArrayBuffer>);
  const found: Blob[] = [];
  // each plane split at its Otsu threshold and a little to either side of it: a tile's one
  // threshold often joins a shape to its surroundings or breaks it up, where a nearby one does not
  for (const f of fs) { const t = otsu(f); if (!Number.isNaN(t)) for (const d of splits) blobs(f, w, h, t + d, found, minSide, maxSide, maxSide); }
  found.sort((a, b) => b.q - a.q);
  const out: { x: number; y: number; side: number; c: number; e: Float32Array }[] = [];
  for (const b of found) {
    if (b.c < minContrast) continue;
    const x = (b.x0 + b.x1) / 2, y = (b.y0 + b.y1) / 2, side = Math.max(b.x1 - b.x0, b.y1 - b.y0) + 1;
    if (out.some((o) => Math.abs(o.x - x) < 3 && Math.abs(o.y - y) < 3 && Math.abs(o.side - side) < 0.15 * side)) continue;
    out.push({ x, y, side, c: b.c, e: featureOf(fit(b)) });
  }
  return out;
}

/** The box as its shape alone (featureOf of its silhouette): the dot product of two is how well
 * their shapes, fills and dents, agree (1 the same, 0 unrelated). All zeros when the box holds no shape. `turn`: of the shape turned
 * that many degrees clockwise. */
export function shapeFeature(p: Patch, turn = 0): Float32Array {
  const m = silhouette(p, turn);
  return m ? featureOf(m) : new Float32Array(SHAPE_N * SHAPE_N);
}

let dullShapes: Float32Array[] | null = null;
/** How much a shape (its feature) is just a plain one: its best overlap with a disc, an oval, a
 * square or a bar at any turn. Whatever is in a box, Otsu finds some lump in it, and a
 * lump overlaps any fat drawing well: a search takes off what a hit has of this beyond the query. */
const plainOf = new WeakMap<Float32Array, number>();
export function dullness(e: Float32Array): number {
  let r = plainOf.get(e);
  if (r !== undefined) return r;
  if (!dullShapes) {
    dullShapes = [];
    const S = 64, mk = (inside: (u: number, v: number) => boolean): Patch => ({ size: S, channels: 1,
      data: Float32Array.from({ length: S * S }, (_, k) => (inside(((k % S) - 31.5) / 22, (Math.floor(k / S) - 31.5) / 22) ? 255 : 0)) });
    const plain: [Patch, number][] = [];
    for (const a of [1, 0.65, 0.4]) plain.push([mk((u, v) => u * u + (v / a) * (v / a) < 1), 180], [mk((u, v) => Math.abs(u) < 1 && Math.abs(v) < a), 180]);
    plain.push([mk((u, v) => Math.abs(u) < 1 && Math.abs(v) < 0.22), 180]);
    for (const [p, span] of plain) for (let t = 0; t < span; t += SHAPE_TURN) dullShapes.push(shapeFeature(p, t));
  }
  r = 0;
  for (const b of dullShapes) { let t = 0; for (let i = 0; i < e.length; i++) t += e[i] * b[i]; if (t > r) r = t; }
  plainOf.set(e, r);
  return r;
}
