// "Shape only": boxes compared by the filled-in outline of the main thing in them (src/shape.ts),
// and a search run on it with no model. Run: npm test
import { test } from "node:test";
import assert from "node:assert/strict";
import { Embedder, MODELS, dot, type Patch } from "../src/embedder.ts";
import { DEFAULT_MATCH, NOWHERE, Search } from "../src/search.ts";
import { SHAPE_N, shapeFeature, silhouette } from "../src/shape.ts";
import type { Level, Region, Source, Vec3 } from "../src/sources.ts";

type Shape = (u: number, v: number) => boolean;  // u, v in -1..1 across the shape's own square
const ring: Shape = (u, v) => { const r = Math.hypot(u, v); return r < 1 && r > 0.55; };
const ell: Shape = (u, v) => Math.abs(u) < 1 && Math.abs(v) < 1 && (u < -0.4 || v > 0.4);  // an L
const bar: Shape = (u, v) => Math.abs(u) < 1 && Math.abs(v) < 0.3;
/** A grey box with `shape` in it at (cx, cy), half-side r: `fg` on `bg`, a little texture on both. */
function box(shape: Shape, size = 64, cx = 32, cy = 32, r = 18, fg = 200, bg = 80, turn = 0): Patch {
  const data = new Float32Array(size * size), c = Math.cos(turn), s = Math.sin(turn);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const a = (x - cx) / r, b = (y - cy) / r, u = a * c + b * s, v = -a * s + b * c;
    data[y * size + x] = (shape(u, v) ? fg : bg) + 6 * Math.sin(x * 1.7 + y * 0.9);
  }
  return { data, size, channels: 1 };
}

test("a shape is the same shape wherever it sits in the box, at any size, bright or dark", () => {
  const a = shapeFeature(box(ring));
  assert.equal(a.length, SHAPE_N * SHAPE_N);
  assert.ok(Math.abs(dot(a, a) - 1) < 1e-4, "unit length");
  assert.ok(dot(a, shapeFeature(box(ring, 64, 24, 38, 12))) > 0.85, "moved and smaller");
  assert.ok(dot(a, shapeFeature(box(ring, 128, 70, 60, 40))) > 0.85, "in a bigger box");
  assert.ok(dot(a, shapeFeature(box(ring, 64, 32, 32, 18, 60, 190))) > 0.85, "dark on bright");
  assert.ok(dot(a, shapeFeature(box(ell))) < 0.7, "a ring is not an L");
  // dents count: an H is not the block it nearly fills (its two notches are where the block is full)
  const aitch: Shape = (u, v) => Math.abs(u) < 1 && Math.abs(v) < 1 && (Math.abs(u) > 0.45 || Math.abs(v) < 0.25), block: Shape = (u, v) => Math.abs(u) < 1 && Math.abs(v) < 1;
  assert.ok(dot(shapeFeature(box(aitch)), shapeFeature(box(block))) < 0.5, "an H is not a block");
  assert.ok(dot(shapeFeature(box(aitch)), shapeFeature(box(aitch, 64, 26, 36, 14))) > 0.85, "an H is an H");
  assert.ok(dot(shapeFeature(box(ell)), shapeFeature(box(bar))) < 0.6, "an L is not a bar");
  assert.ok(dot(shapeFeature(box(ell)), shapeFeature(box(ell, 64, 32, 32, 18, 200, 80, Math.PI / 2))) < 0.6, "nor an L turned a quarter");
});

test("the box's edge is never part of a shape, and a box with nothing in it has none", () => {
  assert.equal(silhouette(box(() => false)), null, "texture alone");
  assert.equal(silhouette(box(bar, 64, 32, 32, 40)), null, "a bar running out of the box on both sides");
  assert.ok(shapeFeature(box(bar, 64, 32, 32, 40)).every((v) => v === 0));
  const hole = silhouette(box(ring))!;
  assert.equal(hole[(SHAPE_N / 2) * SHAPE_N + SHAPE_N / 2], 0, "the ring's hole is kept");
});

test("in colour, a shape that differs only in hue is found", () => {
  const data = new Float32Array(64 * 64 * 3);
  for (let y = 0; y < 64; y++) for (let x = 0; x < 64; x++) {
    const inside = ring((x - 32) / 18, (y - 32) / 18), i = (y * 64 + x) * 3;
    // the same brightness (0.299 r + 0.587 g + 0.114 b) inside and out
    data[i] = inside ? 40 : 160; data[i + 1] = 120; data[i + 2] = inside ? 200 : 200 - 120 * 0.299 / 0.114 + 0;
  }
  const e = shapeFeature({ data, size: 64, channels: 3 });
  assert.ok(dot(e, shapeFeature(box(ring))) > 0.85);
});

/** A 1024 x 1024 grey image with shapes planted in it; 5 levels, 256 px tiles. */
function source(name: string, planted: { s: Shape; x: number; y: number; r: number; turn?: number }[]): Source {
  const f = (y: number, x: number) => {
    for (const p of planted) {
      const c = Math.cos(p.turn ?? 0), s = Math.sin(p.turn ?? 0), a = (x - p.x) / p.r, b = (y - p.y) / p.r;
      if (Math.abs(a) < 1.5 && Math.abs(b) < 1.5 && p.s(a * c + b * s, -a * s + b * c)) return 210;
    }
    return 90 + 8 * Math.sin(x / 5) * Math.cos(y / 7);
  };
  const levels: Level[] = [];
  for (let k = 0; k < 5; k++) levels.push({ shape: [1, 1024 >> k, 1024 >> k], chunk: [1, 256, 256], scale: [1, 2 ** k, 2 ** k] });
  return {
    name, dims: 2, channels: 1, levels, unit: "px", bytesRead: 0,
    async read(level: number, lo: Vec3, hi: Vec3): Promise<Region> {
      const h = hi[1] - lo[1], w = hi[2] - lo[2], s = 2 ** level, out = new Float32Array(h * w);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) out[y * w + x] = f((lo[1] + y) * s, (lo[2] + x) * s);
      return { data: out, shape: [1, h, w], channels: 1 };
    },
  } as Source;
}

test("a search by shape alone: a drawn ring finds the rings, off the grid and at other sizes, not the Ls", async () => {
  const rings = [{ x: 150, y: 140, r: 16 }, { x: 517, y: 333, r: 21 }, { x: 800, y: 790, r: 12 }];  // none centred on the 64 px grid
  const ells = [{ x: 300, y: 600, r: 18 }, { x: 700, y: 200, r: 18 }];
  const src = source("shapes", [...rings.map((p) => ({ ...p, s: ring })), ...ells.map((p) => ({ ...p, s: ell }))]);
  const emb = new Embedder(() => "none");
  emb.use("shape");
  assert.ok(MODELS.find((m) => m.id === "shape")?.feature);
  // drawn faintly, a dark pen on dark data: tones 22 on 30
  const sketch = { data: Float32Array.from({ length: 64 * 64 }, (_, k) => (ring(((k % 64) - 32) / 20, (Math.floor(k / 64) - 32) / 20) ? 22 : 30)), size: 64, channels: 1 };
  const s = new Search(src, emb, NOWHERE, { working: 0, patch: 64, region: [[0, 0, 0], [1, 1024, 1024]], topN: 10, sketch });
  await s.start();
  assert.equal(s.state.phase, "done");
  const near = (p: { x: number; y: number }) => s.state.hits.find((h) => Math.abs(h.center[2] - p.x) <= 32 && Math.abs(h.center[1] - p.y) <= 32);  // (hits come best first)
  for (const p of rings) { const h = near(p); assert.ok(h && h.score > 0.8, `the ring at ${p.x}, ${p.y} scores ${h?.score}`); }
  const top3 = s.state.hits.slice(0, 3);
  assert.ok(top3.every((h) => rings.some((p) => Math.abs(h.center[2] - p.x) <= 32 && Math.abs(h.center[1] - p.y) <= 32)), "the three best are the three rings");
  for (const p of ells) assert.ok((near(p)?.score ?? 0) < 0.7, `the L at ${p.x}, ${p.y} is no hit`);
});

test("a drawn L finds Ls turned any way with any rotation, says by how much, and not a mirrored one", async () => {
  // an L with a long stem and a short foot (one with equal arms is its own mirror image), and it mirrored: no turn makes that an L
  const ell: Shape = (u, v) => Math.abs(u) < 0.6 && Math.abs(v) < 1 && (u < -0.25 || v > 0.55), jay: Shape = (u, v) => ell(-u, v);
  const src = source("ells", [{ s: ell, x: 420, y: 430, r: 18, turn: Math.PI / 2 }, { s: ell, x: 200, y: 760, r: 14, turn: (40 * Math.PI) / 180 },
    { s: jay, x: 760, y: 240, r: 14, turn: 0.3 }, { s: bar, x: 700, y: 700, r: 18 }]);
  const emb = new Embedder(() => "none");
  emb.use("shape");
  const sketch = box(ell, 64, 32, 32, 20, 30, 128), opt = { working: 0, patch: 64, region: [[0, 0, 0], [1, 1024, 1024]] as [Vec3, Vec3], topN: 10, sketch };
  const at = (s: Search, x = 420, y = 430) => s.state.hits.find((h) => Math.abs(h.center[2] - x) <= 32 && Math.abs(h.center[1] - y) <= 32);
  const plain = new Search(src, emb, NOWHERE, opt);
  await plain.start();
  assert.ok((at(plain)?.score ?? 0) < 0.6, `as drawn: ${at(plain)?.score}`);
  const any = new Search(src, emb, NOWHERE, { ...opt, match: { ...DEFAULT_MATCH, rotations: true } });
  await any.start();
  const q = at(any), o = at(any, 200, 760), j = at(any, 760, 240);
  assert.ok((q?.score ?? 0) > 0.8, `a quarter turn: ${q?.score}`);
  assert.ok((o?.score ?? 0) > 0.75, `40 degrees: ${o?.score}`);
  assert.equal(any.explain(q!.index)?.variant, "t90", "turned a quarter clockwise");
  assert.ok(["t30", "t45"].includes(any.explain(o!.index)?.variant ?? ""), `40 degrees is called ${any.explain(o!.index)?.variant}`);
  assert.ok((j?.score ?? 0) < Math.min(q!.score, o!.score) - 0.1, `the mirrored L scores ${j?.score}`);
  assert.deepEqual(new Set(any.state.hits.slice(0, 2)), new Set([q, o]), "the two Ls are the two best");
});

test("a drawing whose strokes run to the pad's edge is still its shape; a blank one is an error, not a search", async () => {
  const aitch: Shape = (u, v) => Math.abs(u) < 1 && Math.abs(v) < 1 && (Math.abs(u) > 0.45 || Math.abs(v) < 0.25);
  const src = source("aitches", [{ s: aitch, x: 420, y: 430, r: 18 }, { s: ring, x: 700, y: 700, r: 18 }]);
  const emb = new Embedder(() => "none");
  emb.use("shape");
  // white on black, the two stems from the top edge to the bottom edge
  const sketch = { data: Float32Array.from({ length: 64 * 64 }, (_, k) => { const x = k % 64, y = Math.floor(k / 64); return (x >= 10 && x < 22) || (x >= 42 && x < 54) || (x >= 10 && x < 54 && y >= 26 && y < 38) ? 255 : 10; }), size: 64, channels: 1 };
  const opt = { working: 0, patch: 64, region: [[0, 0, 0], [1, 1024, 1024]] as [Vec3, Vec3], topN: 10 };
  const s = new Search(src, emb, NOWHERE, { ...opt, sketch });
  await s.start();
  assert.equal(s.state.phase, "done");
  const top = s.state.hits[0];
  assert.ok(top.score > 0.55 && Math.abs(top.center[2] - 420) <= 32 && Math.abs(top.center[1] - 430) <= 32, `the H is the best hit: ${top.center} ${top.score}`);
  const none = new Search(src, emb, NOWHERE, { ...opt, sketch: { data: new Float32Array(64 * 64).fill(30), size: 64, channels: 1 } });
  await none.start();
  assert.equal(none.state.phase, "error");
});
