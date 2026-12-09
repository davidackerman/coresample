// Multiscale sources for coresample's page. Every source presents the same thing: a pyramid
// of levels, finest first, each 2x coarser than the one before in y and x (and z for a
// volume), read as regions of 0-255 floats laid out z, y, x, channel. A 2-D image is a volume
// one voxel deep (z = 1), so the search code has one path for both.
//
// OME-Zarr (zarr v2 and v3, any host with CORS) is read with zarrita; tile pyramids (XYZ / TMS
// web maps, WMTS-style templates, Deep Zoom) by fetching and decoding the image tiles.
import { decodeOff } from "./decode.ts";
import * as zarr from "zarrita";

export type Vec3 = [number, number, number];
export interface Level { shape: Vec3; chunk: Vec3; scale: Vec3 }
export interface Region { data: Float32Array; shape: Vec3; channels: number }

export interface Source {
  name: string;
  dims: 2 | 3;
  channels: 1 | 3;
  levels: Level[];
  unit: string;
  attribution?: string;
  /** Bytes fetched from the network so far (compressed, as stored). */
  bytesRead: number;
  /** Chunks (tiles) the reads have taken so far, fetched, cached or missing: the progress of a long read. */
  chunksRead?: number;
  /** The box [lo, hi) of a level. With `zStep` > 1 only every zStep-th plane from lo[0] (shape[0]
   * = ceil((hi[0] - lo[0]) / zStep)); a source may ignore it and return every plane (check shape[0]). */
  read(level: number, lo: Vec3, hi: Vec3, zStep?: number): Promise<Region>;
  /** How the reads look now, when that can change (a multi-channel image's mix): cache keys. */
  look?(): string;
  /** A link that opens the original data at a place, when there is a viewer for it. */
  link?(level: number, center: Vec3): string | null;
  /** Forget every chunk kept (the bench: each run starts cold). */
  flush?(): void;
}

/** How the readers fetch. `noStore`: past the browser's HTTP cache too (the bench, `?bench=`,
 * so a run does not read what the run before it downloaded). */
export const net = { noStore: typeof location !== "undefined" && new URL(location.href).searchParams.has("bench") };
/** fetch's options for a read (with `init`, e.g. a range header). */
export function readInit(init?: RequestInit): RequestInit | undefined {
  return net.noStore ? { ...init, cache: "no-store" } : init;
}

export function normalizeUrl(url: string): string {
  url = url.trim().replace(/^(zarr[23]?|n5):\/\//, "").replace(/\/+$/, "");
  if (url.startsWith("s3://")) {
    const [bucket, ...key] = url.slice(5).split("/");
    return `https://${bucket}.s3.amazonaws.com/${key.join("/")}`;
  }
  if (url.startsWith("gs://")) return "https://storage.googleapis.com/" + url.slice(5);
  return url;
}

/** Other addresses of the same data. S3 and IDR speak HTTP/1.1, so a browser opens at most 6
 * connections to one address; spread over several, more chunks download at once. Each is
 * checked before use (a bucket outside us-east-1 fails the guessed ones). */
export function mirrorsOf(url: string): string[] {
  const idr = ["https://livingobjects.ebi.ac.uk/idr/", "https://uk1s3.embassy.ebi.ac.uk/idr/"];
  for (const [a, b] of [idr, [idr[1], idr[0]]]) if (url.startsWith(a)) return [b + url.slice(a.length)];
  return s3Mirrors(url);
}
function s3Mirrors(url: string): string[] {
  const m = url.match(/^https:\/\/(?:([a-z0-9-]+)\.s3[.-]([a-z0-9-]+\.)?amazonaws\.com|s3[.-]([a-z0-9-]+\.)?amazonaws\.com\/([a-z0-9.-]+))(\/.*)?$/);
  if (!m) return [];
  const bucket = m[1] ?? m[4], reg = (m[2] ?? m[3] ?? "").replace(/\.$/, ""), key = m[5] ?? "";
  const region = reg && reg !== "dualstack" ? reg : "us-east-1";
  const all = [`https://${bucket}.s3.amazonaws.com${key}`, `https://${bucket}.s3.${region}.amazonaws.com${key}`,
               `https://s3.amazonaws.com/${bucket}${key}`, `https://s3.${region}.amazonaws.com/${bucket}${key}`,
               `https://${bucket}.s3.dualstack.${region}.amazonaws.com${key}`];
  return [...new Set(all)].filter((u) => u !== url);
}

// ---------------------------------------------------------------------------------------
// A small byte-bounded LRU, shared by the readers so display and search reuse fetches
// ---------------------------------------------------------------------------------------

export class Lru<V> {
  private map = new Map<string, { v: V; size: number }>();
  private total = 0;
  private limit: number;
  constructor(limit: number) { this.limit = limit; }
  /** Bytes kept now. */
  get size() { return this.total; }
  /** A new bound (the least recently used go until the rest fit). */
  setLimit(limit: number) { this.limit = limit; this.evict(); }
  clear() { this.map.clear(); this.total = 0; }
  get(k: string): V | undefined {
    const e = this.map.get(k);
    if (!e) return undefined;
    this.map.delete(k);
    this.map.set(k, e);
    return e.v;
  }
  set(k: string, v: V, size: number) {
    const old = this.map.get(k);
    if (old) { this.total -= old.size; this.map.delete(k); }
    this.map.set(k, { v, size });
    this.total += size;
    this.evict();
  }
  /** The entry `k`'s real size, once known (if it still holds `v`). */
  resize(k: string, v: V, size: number) {
    const e = this.map.get(k);
    if (!e || e.v !== v) return;
    this.total += size - e.size;
    e.size = size;
    this.evict();
  }
  private evict() {
    for (const [key, e] of this.map) {
      if (this.total <= this.limit) break;
      this.map.delete(key);
      this.total -= e.size;
    }
  }
}

// ---------------------------------------------------------------------------------------
// OME-Zarr
// ---------------------------------------------------------------------------------------

/** A fetch store that counts bytes and keeps recent chunks (display and search share them),
 * reading through more than one address of the same data when it has them. */
class CountingStore {
  bytes = 0;
  chunks = 0;  // keys asked for (fetched, cached or missing)
  private inners: zarr.FetchStore[];
  private first: { key: string; n: number } | null = null;  // a file read, to check other addresses with
  private cache = new Lru<Uint8Array | null>(768 << 20);
  private pending = new Map<string, Promise<Uint8Array | undefined>>();
  constructor(url: string) { this.inners = [new zarr.FetchStore(url, { overrides: readInit() })]; }
  flush() { this.cache.clear(); }
  /** Addresses in use. */
  get addresses() { return this.inners.length; }
  /** Each key always to the same address (so the browser's cache works); retries to the first. */
  private pick(key: string, attempt: number): zarr.FetchStore {
    if (this.inners.length === 1 || attempt > 0) return this.inners[0];
    let h = 0;
    for (let i = 0; i < key.length; i++) h = (h * 31 + key.charCodeAt(i)) | 0;
    return this.inners[Math.abs(h) % this.inners.length];
  }
  /** Other addresses of the same data, each used only if it returns a file already read, whole. */
  async addMirrors(urls: string[]) {
    const f = this.first;
    if (!f || !urls.length) return;
    const ok = await Promise.all(urls.map(async (u) => {
      try { const r = await fetch(u + f.key); return r.ok && (await r.arrayBuffer()).byteLength === f.n; } catch { return false; }
    }));
    urls.forEach((u, i) => { if (ok[i]) this.inners.push(new zarr.FetchStore(u, { overrides: readInit() })); });
  }
  async get(key: zarr.AbsolutePath, opts?: RequestInit): Promise<Uint8Array | undefined> {
    try { return await this.getOnce(key, key, (s) => s.get(key, opts), true); } finally { this.chunks++; }
  }
  /** Part of a file: a chunk in a shard (zarr v3), or the shard's index (its end, not counted as a chunk). */
  async getRange(key: zarr.AbsolutePath, range: ByteRange, opts?: RequestInit): Promise<Uint8Array | undefined> {
    const suffix = "suffixLength" in range, k = `${key}#${suffix ? `-${range.suffixLength}` : `${range.offset}+${range.length}`}`;
    try { return await this.getOnce(k, key, (s) => s.getRange(key, range, opts), false); } finally { if (!suffix) this.chunks++; }
  }
  private async getOnce(k: string, key: string, read: (s: zarr.FetchStore) => Promise<Uint8Array | undefined>, whole: boolean): Promise<Uint8Array | undefined> {
    const hit = this.cache.get(k);
    if (hit !== undefined) return hit ?? undefined;
    let p = this.pending.get(k);
    if (!p) {
      p = (async () => {
        let err: unknown;
        for (let attempt = 0; attempt < 4; attempt++) {  // transient network failures: retry
          try {
            const v = await read(this.pick(key, attempt));
            if (v) { this.bytes += v.byteLength; if (whole) this.first ??= { key, n: v.byteLength }; }
            this.cache.set(k, v ?? null, v ? v.byteLength : 64);
            return v;
          } catch (e) {
            err = e;
            await new Promise((r) => setTimeout(r, 250 * 2 ** attempt));
          }
        }
        throw err;
      })().finally(() => this.pending.delete(k));
      this.pending.set(k, p);
    }
    return p;
  }
}
type ByteRange = { offset: number; length: number } | { suffixLength: number };

interface OmeAxis { name: string; type?: string }

/** A channel of a multi-channel image as the viewer shows it and the search reads it: its
 * colour (red, green, blue, 0-1), the values shown black to full colour, and whether it is on. */
export interface Channel { index: number; label: string; color: [number, number, number]; range: [number, number]; visible: boolean }
/** Colours for channels the metadata gives none: ImageJ's composite order (3 channels: RGB). */
const CHANNEL_COLOURS: [number, number, number][] = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0]];
/** The most channels offered, one viewer layer each. */
const MAX_CHANNELS = 16;

export class OmeZarrSource implements Source {
  name: string;
  dims: 2 | 3 = 3;
  /** The channels of an image with more than one (else none), as it opens: from its metadata
   * (omero), else the first three on, in ImageJ's colours, each stretched over its own values. */
  chans: Channel[] = [];
  private mix: Channel[] | null = null;  // as the viewer shows them when the search started (setMix)
  /** 3: colour (two or more channels mixed), 1: grey (one channel, or no channel axis). */
  get channels(): 1 | 3 { return this.chans.length && this.mixed().length > 1 ? 3 : 1; }
  /** The channels the search reads: those on (none on: the first). */
  mixed(): Channel[] {
    const on = (this.mix ?? this.chans).filter((c) => c.visible);
    return on.length ? on : this.chans.slice(0, 1);
  }
  /** The channels as the viewer shows them now (null: as they opened). Only between searches:
   * a search reads one way throughout. */
  setMix(m: Channel[] | null) {
    const n = this.axes.c >= 0 ? this.arrays[0].shape[this.axes.c] : 1;
    this.mix = m && m.map((c) => ({ ...c, index: Math.min(n - 1, Math.max(0, c.index)) }));
  }
  look(): string { return this.chans.length ? JSON.stringify(this.mixed().map((c) => [c.index, c.color, c.range])) : ""; }
  levels: Level[] = [];
  unit = "";
  attribution?: string;
  private store: CountingStore;
  private arrays: zarr.Array<zarr.DataType, CountingStore>[] = [];
  private axes: { z: number; y: number; x: number; c: number; t: number; n: number } = { z: -1, y: -1, x: -1, c: -1, t: -1, n: 0 };
  private window: [number, number] | null = null;  // intensity window for non-uint8 data
  private ngUrl: string;
  private axisInfo: OmeAxis[] = [];

  url: string;
  private constructor(url: string, name?: string) {
    this.url = url;
    this.store = new CountingStore(url);
    this.name = name ?? url.split("/").slice(-3).join("/");
    this.ngUrl = url;
  }
  /** Bytes downloaded: the store's, or for data made on the fly from another file (a remote
   * TIFF), what that file's reader downloaded. */
  get bytesRead() { return this.netBytes ? this.netBytes() : this.store.bytes; }
  private netBytes: (() => number) | null = null;
  get chunksRead() { return this.store.chunks; }
  flush() { this.store.flush(); }

  static async open(url: string, name?: string, { mirrors = true, bytes }: { mirrors?: boolean; bytes?: () => number } = {}): Promise<OmeZarrSource> {
    const s = new OmeZarrSource(normalizeUrl(url), name);
    s.netBytes = bytes ?? null;
    const root = zarr.root(s.store);
    const grp = await zarr.open(root, { kind: "group" });
    let attrs = grp.attrs as Record<string, any>;
    if (attrs.ome) attrs = attrs.ome;
    const ms = attrs.multiscales?.[0];
    if (!ms) throw new Error(`no OME multiscales at ${s.url}`);
    const axes: OmeAxis[] = (ms.axes ?? []).map((a: any) => (typeof a === "string" ? { name: a } : a));
    const names = axes.map((a) => a.name.toLowerCase());
    s.axes = { z: names.indexOf("z"), y: names.indexOf("y"), x: names.indexOf("x"),
               c: names.findIndex((n, i) => n === "c" || axes[i].type === "channel"), t: names.indexOf("t"), n: names.length };
    if (s.axes.y < 0 || s.axes.x < 0) throw new Error("need y and x axes");
    s.dims = 2;  // a z axis of extent 1 (as IDR's 2-D images carry) is still an image
    s.unit = (axes[s.axes.x] as any).unit ?? "";
    s.axisInfo = axes;
    // every level's metadata at once (one round trip, not one per level)
    const arrs = await Promise.all(ms.datasets.map((d: any) => zarr.open(root.resolve(d.path), { kind: "array" })));
    for (const [k, d] of (ms.datasets as any[]).entries()) {
      const arr = arrs[k];
      s.arrays.push(arr as any);
      const sc = (d.coordinateTransformations ?? []).find((t: any) => t.type === "scale")?.scale ?? names.map(() => 1);
      const pick = (v: number[], i: number, dflt: number) => (i >= 0 ? v[i] : dflt);
      s.levels.push({
        shape: [pick(arr.shape, s.axes.z, 1), arr.shape[s.axes.y], arr.shape[s.axes.x]],
        chunk: [pick(arr.chunks, s.axes.z, 1), arr.chunks[s.axes.y], arr.chunks[s.axes.x]],
        scale: [pick(sc, s.axes.z, 1), sc[s.axes.y], sc[s.axes.x]],
      });
    }
    if (s.axes.z >= 0 && s.arrays[0].shape[s.axes.z] > 1) s.dims = 3;
    if (mirrors) await s.store.addMirrors(mirrorsOf(s.url));
    const nc = s.axes.c >= 0 ? s.arrays[0].shape[s.axes.c] : 1;
    const dt = String(s.arrays[0].dtype);
    if (nc > 1) await s.openChannels(Math.min(nc, MAX_CHANNELS), attrs.omero?.channels ?? [], dt);
    else if (dt !== "uint8") {  // window from the coarsest level, then every read maps to 0-255
      const L = s.levels.length - 1, sh = s.levels[L].shape;
      s.window = [0, 1];
      const r = await s.readRaw(L, [0, 0, 0], sh);
      const v = Float64Array.from(r.data.filter((x) => x !== 0)).sort();
      s.window = v.length ? [v[Math.floor(v.length * 0.005)], v[Math.floor(v.length * 0.995)]] : [0, 1];
    }
    return s;
  }

  /** Neuroglancer's source string for this image. */
  get ngSource() { return `zarr://${this.url}`; }
  /** The intensity window the search maps to 0-255 (data that is not 8-bit), for the viewer too. */
  get ngRange(): [number, number] | null { return this.window; }

  /** Neuroglancer's global dimensions for this image (x, y and z in metres, at the finest
   * level), so a viewer can open at a place without first fitting the view to the data; null
   * when there are axes besides z, y, x and channel, or the unit is not a length. */
  /** The axes the viewer should show, by its names for them: x and y, and z for a volume (an
   * image with time or a z of extent 1 would otherwise open on its first three axes, t-z-y). */
  ngDisplay(): string[] {
    const name = (i: number) => this.axisInfo[i].name;
    return this.dims === 3 && this.axes.z >= 0 ? [name(this.axes.x), name(this.axes.y), name(this.axes.z)] : [name(this.axes.x), name(this.axes.y)];
  }

  ngDimensions(): Record<string, [number, string]> | null {
    const metres: Record<string, number> = { angstrom: 1e-10, nanometer: 1e-9, micrometer: 1e-6, millimeter: 1e-3, centimeter: 1e-2, meter: 1 };
    const names = this.axisInfo.map((a) => a.name.toLowerCase());
    if (names.some((n, i) => !["z", "y", "x"].includes(n) && i !== this.axes.c)) return null;
    const out: Record<string, [number, string]> = {};
    for (const [n, k] of [["x", 2], ["y", 1], ["z", 0]] as const) {
      if (n === "z" && this.axes.z < 0) continue;
      const u = metres[String((this.axisInfo[this.axes[n]] as any).unit ?? "").toLowerCase()];
      if (!u) return null;
      out[n] = [this.levels[0].scale[k] * u, "m"];
    }
    return out;
  }

  /** Each channel's colour, range and on/off from the metadata; a range not given (data that is
   * not 8-bit), from the channel's own values at the coarsest level. */
  private async openChannels(n: number, omero: any[], dt: string) {
    const hex = (h: unknown): [number, number, number] | null => {
      const m = /^#?([0-9a-f]{6})$/i.exec(String(h ?? ""));
      if (!m) return null;
      const v = parseInt(m[1], 16);
      return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
    };
    const need: number[] = [];
    this.chans = Array.from({ length: n }, (_, k) => {
      const o = omero[k] ?? {}, w = o.window ?? {};
      const given = Number.isFinite(w.start) && Number.isFinite(w.end) && w.end > w.start;
      if (!given && dt !== "uint8") need.push(k);
      return { index: k, label: String(o.label ?? k), color: hex(o.color) ?? CHANNEL_COLOURS[k % CHANNEL_COLOURS.length],
               range: given ? [w.start, w.end] : [0, 255], visible: typeof o.active === "boolean" ? o.active : k < 3 };
    });
    if (!need.length) return;
    const L = this.levels.length - 1, r = await this.readRaw(L, [0, 0, 0], this.levels[L].shape, need);
    need.forEach((k, j) => {
      const v: number[] = [];
      for (let i = j; i < r.data.length; i += need.length) if (r.data[i] !== 0) v.push(r.data[i]);
      const a = Float64Array.from(v).sort();
      this.chans[k].range = a.length && a[a.length - 1] > a[0] ? [a[Math.floor(a.length * 0.005)], a[Math.floor(a.length * 0.995)]] : [0, 1];
    });
  }

  /** Raw values, channels `cs` interleaved (an image with no channel axis: its one). */
  private async readRaw(level: number, lo: Vec3, hi: Vec3, cs: number[] = [0], zStep = 1): Promise<Region> {
    const arr = this.arrays[level];
    const lv = this.levels[level];
    const ax = this.axes, chs = ax.c >= 0 ? cs : [0], C = chs.length;
    const st = this.dims === 3 ? Math.max(1, Math.floor(zStep)) : 1, nz = Math.ceil((hi[0] - lo[0]) / st);
    const out = new Float32Array(nz * (hi[1] - lo[1]) * (hi[2] - lo[2]) * C);
    const a = lo.map((v, i) => Math.max(0, Math.min(v, lv.shape[i]))) as Vec3;
    const b = hi.map((v, i) => Math.max(0, Math.min(v, lv.shape[i]))) as Vec3;
    a[0] = lo[0] + Math.max(0, Math.ceil((a[0] - lo[0]) / st)) * st;  // the first plane kept inside the level
    const shape: Vec3 = [nz, hi[1] - lo[1], hi[2] - lo[2]];
    if (a.some((v, i) => b[i] <= v)) return { data: out, shape, channels: C };
    await Promise.all(chs.map(async (ch, k) => {
      const sel: (number | zarr.Slice | null)[] = new Array(ax.n).fill(0);
      if (ax.z >= 0) sel[ax.z] = this.dims === 3 ? zarr.slice(a[0], b[0], st) : 0;
      sel[ax.y] = zarr.slice(a[1], b[1]);
      sel[ax.x] = zarr.slice(a[2], b[2]);
      if (ax.c >= 0) sel[ax.c] = ch;
      const res = await zarr.get(arr, sel as any);
      const data = res.data as ArrayLike<number>;
      // result axes are the non-integer selections in array order
      const kept = sel.map((s, i) => (typeof s === "number" ? -1 : i)).filter((i) => i >= 0);
      const strideOf = (axis: number) => (axis < 0 || !kept.includes(axis) ? 0 : res.stride[kept.indexOf(axis)]);
      const sz = strideOf(ax.z), sy = strideOf(ax.y), sx = strideOf(ax.x);
      for (let z = a[0]; z < b[0]; z += st)
        for (let y = a[1]; y < b[1]; y++)
          for (let x = a[2]; x < b[2]; x++) {
            const src = ((z - a[0]) / st) * sz + (y - a[1]) * sy + (x - a[2]) * sx;
            out[(((((z - lo[0]) / st) * shape[1] + (y - lo[1])) * shape[2] + (x - lo[2])) * C) + k] = Number(data[src]);
          }
    }));
    return { data: out, shape, channels: C };
  }

  /** 0-255: one channel in grey, or the channels on, each in its colour over its range, added. */
  async read(level: number, lo: Vec3, hi: Vec3, zStep = 1): Promise<Region> {
    if (!this.chans.length) {
      const r = await this.readRaw(level, lo, hi, [0], zStep);
      if (this.window) {
        const [w0, w1] = this.window, k = 255 / Math.max(w1 - w0, 1e-9);
        for (let i = 0; i < r.data.length; i++) r.data[i] = Math.min(255, Math.max(0, (r.data[i] - w0) * k));
      }
      return r;
    }
    const mix = this.mixed(), M = mix.length, r = await this.readRaw(level, lo, hi, mix.map((c) => c.index), zStep);
    const n = r.data.length / M, C = M > 1 ? 3 : 1, out = new Float32Array(n * C);
    // a range set high to low (the viewer's inverted stretch) reads inverted too
    const lo0 = mix.map((c) => c.range[0]), k = mix.map((c) => { const d = c.range[1] - c.range[0]; return 255 / (Math.abs(d) < 1e-9 ? 1e-9 : d); });
    for (let i = 0; i < n; i++)
      for (let m = 0; m < M; m++) {
        const v = Math.min(255, Math.max(0, (r.data[i * M + m] - lo0[m]) * k[m]));
        if (C === 1) out[i] = v;
        else for (let j = 0; j < 3; j++) out[i * 3 + j] += mix[m].color[j] * v;
      }
    if (C === 3) for (let i = 0; i < out.length; i++) if (out[i] > 255) out[i] = 255;
    return { data: out, shape: r.shape, channels: C };
  }

  link(level: number, center: Vec3): string | null {
    if (this.url.startsWith(location.origin + "/")) return null;  // a folder on this computer (src/local.ts)
    const s0 = this.levels[0].scale, f = 2 ** level;
    const pos = [center[0] * (this.dims === 3 ? f : 1) + 0.5, center[1] * f + 0.5, center[2] * f + 0.5];
    const unit = this.unit.startsWith("micro") ? 1e-6 : this.unit.startsWith("nano") || this.unit === "" ? 1e-9 : 1;
    const names = this.dims === 3 ? ["z", "y", "x"] : ["y", "x"];
    const dims: Record<string, [number, string]> = {};
    names.forEach((n, i) => (dims[n] = [s0[this.dims === 3 ? i : i + 1] * unit, "m"]));
    const state = {
      dimensions: dims, position: this.dims === 3 ? pos : pos.slice(1), crossSectionScale: 1, layout: "xy",
      layers: [{ type: "image", source: `zarr://${this.ngUrl}`, name: this.name }],
    };
    return "https://neuroglancer-demo.appspot.com/#!" + encodeURIComponent(JSON.stringify(state));
  }
}

// ---------------------------------------------------------------------------------------
// Tile pyramids (XYZ / TMS / WMTS templates / Deep Zoom)
// ---------------------------------------------------------------------------------------

export interface TileSpec {
  name: string;
  /** URL of tile (col x, row y) at zoom z, where zoom `maxZoom` is the finest. */
  url: (z: number, x: number, y: number) => string;
  tileSize: number;
  maxZoom: number;
  minZoom?: number;
  /** Full-resolution size in pixels (default: a square web-map world, tileSize * 2^maxZoom). */
  width?: number;
  height?: number;
  /** Pixels each tile overlaps its neighbours by (Deep Zoom). */
  overlap?: number;
  channels?: 1 | 3;
  unit?: string;
  pixelSize?: number;  // physical size of a full-resolution pixel, in `unit`
  attribution?: string;
  link?: (zoom: number, x: number, y: number) => string | null;
  /** Requests in flight at once (a cutout service rate-limits: Legacy Surveys refuses a third
   * at once with 429; plain tile CDNs do not). */
  maxConcurrent?: number;
  /** Tiles the viewer shows instead of `url`'s (searches still read `url`): a server's own
   * ready-made tiles that other sites may show but not read (no CORS), on the same pixel grid,
   * `tileSize` px each, zooms counted for that size. */
  display?: { tileSize: number; url: (zoom: number, x: number, y: number) => string };
  /** Zooms whose tiles are broken on the server (truncated, or error pages): the viewer skips
   * them and searches read the next finer zoom, halved. */
  skipZooms?: number[];
}

/** A decoded tile: RGBA, or (planes 1) one plane of luminance. */
export interface Pixels { data: Uint8ClampedArray | Uint8Array; width: number; height: number; planes?: 1 | 4 }
/** Decodes an image to RGBA pixels, or with `grey` to its luminance alone (a quarter of the
 * memory); the browser's decoder by default (tests swap it, and may return RGBA either way). */
export let decodeImage = async (blob: Blob, grey = false): Promise<Pixels> => {
  const off = decodeOff(blob, blob.type, { grey });  // in a worker
  if (off) return off.then((d) => ({ ...d, planes: grey ? 1 : 4 }));
  const bmp = await createImageBitmap(blob);
  const cv = new OffscreenCanvas(bmp.width, bmp.height);
  const ctx = cv.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(bmp, 0, 0);
  const img = ctx.getImageData(0, 0, bmp.width, bmp.height);
  bmp.close();
  if (!grey) return { data: img.data, width: img.width, height: img.height, planes: 4 };
  const n = img.width * img.height, d = img.data, out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = Math.round(0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]);
  return { data: out, width: img.width, height: img.height, planes: 1 };
};
export function setDecoder(f: typeof decodeImage) { decodeImage = f; }

/** Whether an image file arrived whole: a PNG ends with its IEND chunk, a JPEG with its
 * end-of-image marker; WebP and GIF are taken as whole; anything else is not an image (an
 * error page sent with status 200, as ArcGIS servers send their errors). */
async function complete(b: Blob): Promise<boolean> {
  if (b.size < 16) return false;
  const head = new Uint8Array(await b.slice(0, 12).arrayBuffer()), tail = new Uint8Array(await b.slice(b.size - 12).arrayBuffer());
  if (head[0] === 0x89 && head[1] === 0x50) return tail[4] === 0x49 && tail[5] === 0x45 && tail[6] === 0x4e && tail[7] === 0x44;  // ...IEND + CRC
  if (head[0] === 0xff && head[1] === 0xd8) { for (let i = 0; i < 11; i++) if (tail[i] === 0xff && tail[i + 1] === 0xd9) return true; return false; }
  const ascii = String.fromCharCode(...head);
  return (ascii.startsWith("RIFF") && ascii.slice(8, 12) === "WEBP") || ascii.startsWith("GIF8");
}

export class TileSource implements Source {
  name: string;
  dims: 2 | 3 = 2;
  channels: 1 | 3;
  levels: Level[] = [];
  unit: string;
  attribution?: string;
  bytesRead = 0;
  chunksRead = 0;
  // decoded tiles and tile files, bounded by bytes (a count let 4,000 Mars tiles of 1 MiB pile up)
  private cache = new Lru<Promise<Pixels | null>>(768 << 20);
  private nLevels: number;

  spec: TileSpec;
  constructor(spec: TileSpec) {
    this.spec = spec;
    this.name = spec.name;
    this.channels = spec.channels ?? 3;
    this.unit = spec.unit ?? "px";
    this.attribution = spec.attribution;
    const ts = spec.tileSize;
    const W = spec.width ?? ts * 2 ** spec.maxZoom, H = spec.height ?? ts * 2 ** spec.maxZoom;
    this.nLevels = spec.maxZoom - (spec.minZoom ?? 0) + 1;
    for (let i = 0; i < this.nLevels; i++) {
      const f = 2 ** i, px = (spec.pixelSize ?? 1) * f;
      this.levels.push({ shape: [1, Math.ceil(H / f), Math.ceil(W / f)], chunk: [1, ts, ts], scale: [px, px, px] });
    }
  }

  private active = 0;
  private queue: (() => void)[] = [];
  private cool = 0;  // no request starts before this time (the server asked to slow down)
  private urgent: (() => void)[] = [];  // the view's requests waiting: they go before the search's
  /** Requests in flight or waiting for a slot. */
  get waiting() { return this.active + this.queue.length + this.urgent.length; }
  /** One request at a time per slot. The view's (urgent) go first and have slots of their own, so
   * panning and zooming do not wait behind a search's downloads. */
  private async slot<T>(f: () => Promise<T>, urgent = false): Promise<T> {
    const max = this.spec.maxConcurrent ?? 12, mine = urgent || max < 8 ? max : max - 4;
    while (this.active >= mine) await new Promise<void>((r) => (urgent ? this.urgent : this.queue).push(r));
    this.active++;
    try {
      for (let w = this.cool - Date.now(); w > 0; w = this.cool - Date.now()) await new Promise((r) => setTimeout(r, w));
      return await f();
    } finally {
      this.active--;
      if (this.urgent.length) this.urgent.shift()!();
      else if (this.active < (max < 8 ? max : max - 4)) this.queue.shift()?.();
    }
  }

  private blobs = new Lru<Promise<Blob | null>>(256 << 20);
  flush() { this.cache.clear(); this.blobs.clear(); }

  /** The tile's image file (cached), as the viewer draws it and the search decodes it. Some
   * caches serve cut-off images (Esri's Mars CTX, at every zoom here and there; drawn, the
   * missing rows are black bands, and in places a whole block of them repeats one picture) or
   * error pages: such a tile is rebuilt from its four children (sharp), else from its parent's
   * quarter (or grandparent's...), else the file is used as it came. */
  blob(zoom: number, x: number, y: number, urgent = false): Promise<Blob | null> {
    const key = `${zoom}/${x}/${y}`;
    let b = this.blobs.get(key);
    if (!b) {
      const p: Promise<Blob | null> = b = (async () => {
        const raw = await this.fetchTile(zoom, x, y, urgent);
        if (!raw || (await complete(raw))) return raw;
        return (await this.fromChildren(zoom, x, y)) ?? (await this.fromParent(zoom, x, y)) ?? raw;
      })();
      this.blobs.set(key, p, 64 << 10);  // a guess until it arrives
      p.then((v) => this.blobs.resize(key, p, (v?.size ?? 0) + 256), () => this.blobs.resize(key, p, 256));
    }
    return b;
  }

  /** The tile's file as the server sends it (retried; null when there is none). */
  private async fetchTile(zoom: number, x: number, y: number, urgent = false): Promise<Blob | null> {
    for (let attempt = 0, slowed = 0; attempt < 5; attempt++) {
      const wait = 300 * 2 ** attempt;
      try {
        const r = await this.slot(() => fetch(this.spec.url(zoom, x, y), readInit()), urgent);
        if (r.status === 404 || r.status === 400) return null;  // no tile there
        if (r.status >= 500 && r.status !== 503 && attempt >= 1) return null;  // a broken tile (some caches have gaps)
        if (r.status === 429 || r.status === 503) {
          // asked to slow down: every request of this source waits (1, 2, 4, 8 s), and this
          // try does not count as a failure (up to 10 times)
          this.cool = Math.max(this.cool, Date.now() + 1000 * Math.min(8, 2 ** slowed));
          if (++slowed <= 10) attempt--;
          continue;
        }
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const blob = await r.blob();
        this.bytesRead += blob.size;
        return blob;
      } catch (e) {
        // a server error without CORS headers reaches the page as a failed fetch (TypeError):
        // treat it like the 5xx it most likely is, and give up after two tries
        if (e instanceof TypeError && attempt >= 1) return null;
        await new Promise((res) => setTimeout(res, wait));
      }
    }
    return null;
  }

  /** Tile (zoom, x, y) cut from the matching quarter of its parent (or grandparent...),
   * scaled up to a tile: for tiles the server sent cut off. Browser only (null elsewhere). */
  private async fromParent(zoom: number, x: number, y: number, depth = 1): Promise<Blob | null> {
    if (typeof OffscreenCanvas === "undefined" || depth > 3 || zoom - depth < (this.spec.minZoom ?? 0)) return null;
    const pz = zoom - depth, k = 2 ** depth, parent = await this.blob(pz, Math.floor(x / k), Math.floor(y / k));
    if (!parent || !(await complete(parent))) return this.fromParent(zoom, x, y, depth + 1);
    try {
      const img = await createImageBitmap(parent), ts = this.spec.tileSize, part = img.width / k;
      const cv = new OffscreenCanvas(ts, ts), g = cv.getContext("2d")!;
      g.imageSmoothingEnabled = true;
      g.drawImage(img, (x % k) * part, (y % k) * part, part, part, 0, 0, ts, ts);
      img.close();
      return await cv.convertToBlob({ type: "image/png" });
    } catch { return this.fromParent(zoom, x, y, depth + 1); }  // not decodable after all: one more up
  }

  /** Tile (zoom, x, y) from its four children at the next zoom, each as the server sent it and
   * whole, halved. Browser only (null elsewhere). */
  private async fromChildren(zoom: number, x: number, y: number): Promise<Blob | null> {
    if (typeof OffscreenCanvas === "undefined" || zoom >= this.spec.maxZoom) return null;
    const kids = await Promise.all([0, 1, 2, 3].map((i) => this.fetchTile(zoom + 1, 2 * x + (i & 1), 2 * y + (i >> 1))));
    for (const k of kids) if (!k || !(await complete(k))) return null;
    try {
      const ts = this.spec.tileSize, cv = new OffscreenCanvas(ts, ts), g = cv.getContext("2d")!;
      g.imageSmoothingEnabled = true;
      for (let i = 0; i < 4; i++) {
        const img = await createImageBitmap(kids[i]!);
        g.drawImage(img, ((i & 1) * ts) / 2, ((i >> 1) * ts) / 2, ts / 2, ts / 2);
        img.close();
      }
      return await cv.convertToBlob({ type: "image/png" });
    } catch { return null; }
  }

  private tile(zoom: number, x: number, y: number) {
    const key = `${zoom}/${x}/${y}`;
    let t = this.cache.get(key);
    if (!t) {
      const grey = this.channels === 1, ts = this.spec.tileSize;
      const p: Promise<Pixels | null> = t = this.blob(zoom, x, y).then((b) => (b ? decodeImage(b, grey).catch(() => null) : null));
      this.cache.set(key, p, ts * ts * (grey ? 1 : 4));
      p.then((v) => this.cache.resize(key, p, (v?.data.byteLength ?? 0) + 256), () => this.cache.resize(key, p, 256));
    }
    return t;
  }

  async read(level: number, lo: Vec3, hi: Vec3): Promise<Region> {
    if (level > 0 && this.spec.skipZooms?.includes(this.spec.maxZoom - level)) return this.readHalved(level, lo, hi);
    const ts = this.spec.tileSize, ov = this.spec.overlap ?? 0;
    const zoom = this.spec.maxZoom - level;
    const shape: Vec3 = [1, hi[1] - lo[1], hi[2] - lo[2]];
    const C = this.channels;
    const out = new Float32Array(shape[1] * shape[2] * C).fill(NaN);  // NaN = no data (outside, or a tile that failed)
    const L = this.levels[level];
    const y0 = Math.max(0, lo[1]), y1 = Math.min(L.shape[1], hi[1]);
    const x0 = Math.max(0, lo[2]), x1 = Math.min(L.shape[2], hi[2]);
    if (y1 <= y0 || x1 <= x0) return { data: out, shape, channels: C };
    const jobs: Promise<void>[] = [];
    for (let ty = Math.floor(y0 / ts); ty <= Math.floor((y1 - 1) / ts); ty++)
      for (let tx = Math.floor(x0 / ts); tx <= Math.floor((x1 - 1) / ts); tx++)
        jobs.push(this.tile(zoom, tx, ty).then((img) => {
          this.chunksRead++;
          if (!img) return;  // stays NaN
          const ox = tx > 0 ? ov : 0, oy = ty > 0 ? ov : 0;  // Deep Zoom tiles carry their overlap
          const ya = Math.max(y0, ty * ts), yb = Math.min(y1, (ty + 1) * ts);
          const xa = Math.max(x0, tx * ts), xb = Math.min(x1, (tx + 1) * ts);
          for (let y = ya; y < yb; y++) {
            const sy = y - ty * ts + oy;
            if (sy >= img.height) break;
            if (img.planes === 1) {  // luminance already (a grey source)
              const row = sy * img.width - tx * ts + ox, d = (y - lo[1]) * shape[2] - lo[2], xe = Math.min(xb, img.width + tx * ts - ox);
              for (let x = xa; x < xe; x++) out[d + x] = img.data[row + x];
              continue;
            }
            for (let x = xa; x < xb; x++) {
              const sx = x - tx * ts + ox;
              if (sx >= img.width) break;
              const s = (sy * img.width + sx) * 4, d = ((y - lo[1]) * shape[2] + (x - lo[2])) * C;
              if (C === 3) { out[d] = img.data[s]; out[d + 1] = img.data[s + 1]; out[d + 2] = img.data[s + 2]; }
              else out[d] = 0.299 * img.data[s] + 0.587 * img.data[s + 1] + 0.114 * img.data[s + 2];
            }
          }
        }));
    await Promise.all(jobs);
    return { data: out, shape, channels: C };
  }

  /** A level whose zoom the server breaks: the next finer level over twice the box, each 2 x 2
   * block averaged (no data stays no data unless the block has some). */
  private async readHalved(level: number, lo: Vec3, hi: Vec3): Promise<Region> {
    const fine = await this.read(level - 1, [0, lo[1] * 2, lo[2] * 2], [1, hi[1] * 2, hi[2] * 2]);
    const C = this.channels, h = hi[1] - lo[1], w = hi[2] - lo[2], fw = w * 2;
    const out = new Float32Array(h * w * C);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        for (let c = 0; c < C; c++) {
          let sum = 0, n = 0;
          for (const [dy, dx] of [[0, 0], [0, 1], [1, 0], [1, 1]]) {
            const v = fine.data[((2 * y + dy) * fw + (2 * x + dx)) * C + c];
            if (v === v) { sum += v; n++; }
          }
          out[(y * w + x) * C + c] = n ? sum / n : NaN;
        }
    return { data: out, shape: [1, h, w], channels: C };
  }

  link(level: number, center: Vec3): string | null {
    if (!this.spec.link) return null;
    const zoom = this.spec.maxZoom - level;
    return this.spec.link(zoom, center[2], center[1]);
  }
}

/** Luminance of a region (z, y, x), the channel the cheap scores use. */
export function luminance(r: Region): Float32Array {
  if (r.channels === 1) return r.data;
  const n = r.data.length / 3, out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = 0.299 * r.data[3 * i] + 0.587 * r.data[3 * i + 1] + 0.114 * r.data[3 * i + 2];
  return out;
}

/** A Zoomify pyramid (ImageProperties.xml + TileGroupN/z-x-y.jpg), as ESA/Hubble and ESA/Webb
 * publish their large images. Tier t counts ceil(W / (tile * 2^(maxTier - t))) tiles across
 * (OpenLayers' "default" tier sizes); a tile's group is its index over all tiers / 256. */
export async function openZoomify(base: string, name: string, attribution?: string, pixelSize?: number, unit?: string): Promise<TileSource> {
  base = base.replace(/\/+$/, "");
  const xml = await (await fetch(`${base}/ImageProperties.xml`)).text();
  const attr = (k: string) => Number(new RegExp(`${k}\\s*=\\s*["'](\\d+)["']`, "i").exec(xml)![1]);
  const W = attr("WIDTH"), H = attr("HEIGHT"), ts = attr("TILESIZE"), total = attr("NUMTILES");
  const tiers: [number, number][] = [];
  for (let f = 1; ; f *= 2) {
    tiers.unshift([Math.ceil(W / (ts * f)), Math.ceil(H / (ts * f))]);
    if (W / f <= ts && H / f <= ts) break;
  }
  const cum = [0];
  for (const [nx, ny] of tiers) cum.push(cum[cum.length - 1] + nx * ny);
  if (cum[cum.length - 1] !== total) console.warn(`zoomify ${name}: computed ${cum[cum.length - 1]} tiles, file says ${total}`);
  const maxZoom = tiers.length - 1;
  return new TileSource({
    name, tileSize: ts, maxZoom, width: W, height: H, channels: 3, attribution, pixelSize, unit,
    url: (z, x, y) => `${base}/TileGroup${Math.floor((cum[z] + y * tiers[z][0] + x) / 256)}/${z}-${x}-${y}.jpg`,
  });
}

/** A field of the DESI Legacy Imaging Surveys as a tile pyramid built from the survey's cutout
 * service (its map tiles send no CORS header; cutout.jpg does). The field is `size` pixels of
 * `pixscale` arcsec around (ra0, dec0), north up and east left; each tile is a cutout centred on
 * the tile at that level's pixel scale (a flat approximation, fine over a degree or two). */
export function legacySurvey(ra0: number, dec0: number, layer = "ls-dr9", size = 16384, pixscale = 0.262, name?: string): TileSource {
  const ts = 512, maxZoom = Math.round(Math.log2(size / ts));
  const cosd = Math.cos((dec0 * Math.PI) / 180);
  return new TileSource({
    name: name ?? `Legacy Surveys ${layer} at RA ${ra0.toFixed(3)}, Dec ${dec0.toFixed(3)}`,
    tileSize: ts, maxZoom, width: size, height: size, channels: 3, unit: "arcsec", pixelSize: pixscale,
    attribution: "DESI Legacy Imaging Surveys (legacysurvey.org), cutout service",
    maxConcurrent: 2,
    url: (z, x, y) => {
      const level = maxZoom - z, ps = pixscale * 2 ** level, n = size / 2 ** level;
      const dx = ((x + 0.5) * ts - n / 2) * ps, dy = ((y + 0.5) * ts - n / 2) * ps;  // arcsec from the field centre
      const ra = ra0 - dx / 3600 / cosd, dec = dec0 - dy / 3600;
      return `https://www.legacysurvey.org/viewer/cutout.jpg?ra=${ra.toFixed(6)}&dec=${dec.toFixed(6)}&layer=${layer}&pixscale=${ps.toFixed(4)}&size=${ts}`;
    },
    link: (zoom, x, y) => {
      const level = maxZoom - zoom, ps = pixscale * 2 ** level, n = size / 2 ** level;
      const ra = ra0 - ((x - n / 2) * ps) / 3600 / cosd, dec = dec0 - ((y - n / 2) * ps) / 3600;
      return `https://www.legacysurvey.org/viewer?ra=${ra.toFixed(5)}&dec=${dec.toFixed(5)}&layer=${layer}&zoom=14`;
    },
  });
}

/** The whole sky from the Legacy Surveys cutout service (its map tiles do not allow cross-origin
 * reads; its cutouts do), as its own viewer lays it out: a Mercator map (shapes kept, so stars
 * stay round; declination to +/-85 degrees), right ascension 360 at the left as on the sky,
 * 0.31\u2033/px at the equator at the finest zoom. Each tile is a square cutout centred on the
 * tile at the map's scale there. The cutouts are flat (tangent-plane) pictures, so tiles that
 * span many degrees (zoomed far out) line up only roughly; past 22 degrees a tile the service
 * gets slow. */
export function legacySky(layer = "ls-dr10"): TileSource {
  const ts = 512, maxZoom = 13, minZoom = 4, W = ts * 2 ** maxZoom, eq = 1296000 / W;  // arcsec per pixel at the equator
  const dec = (fy: number) => (Math.atan(Math.sinh(Math.PI * (1 - (2 * fy) / W))) * 180) / Math.PI;
  return new TileSource({
    name: `Legacy Surveys ${layer.replace("ls-", "").toUpperCase()}, the whole sky`, tileSize: ts, maxZoom, minZoom,
    width: W, height: W, channels: 3, unit: "arcsec", pixelSize: eq,
    attribution: "DESI Legacy Imaging Surveys (legacysurvey.org), cutout service", maxConcurrent: 2,
    // the viewer's own tiles (ready-made, about 0.5 s each against 1-28 s for a cutout) to look at:
    // they have no CORS, so searches cannot read them; 256 px, the same grid one zoom finer
    display: { tileSize: 256, url: (z, x, y) => `https://www.legacysurvey.org/viewer/${layer}/1/${z}/${x}/${y}.jpg` },
    url: (z, x, y) => {
      const f = 2 ** (maxZoom - z), ra = 360 - (((x + 0.5) * ts * f) / W) * 360, d = dec((y + 0.5) * ts * f);
      const ps = eq * f * Math.cos((d * Math.PI) / 180);
      return `https://www.legacysurvey.org/viewer/cutout.jpg?ra=${(((ra % 360) + 360) % 360).toFixed(6)}&dec=${d.toFixed(6)}&layer=${layer}&pixscale=${ps.toFixed(4)}&size=${ts}`;
    },
    link: (zoom, x, y) => {
      const f = 2 ** (maxZoom - zoom);
      return `https://www.legacysurvey.org/viewer?ra=${(360 - ((x * f) / W) * 360).toFixed(5)}&dec=${dec(y * f).toFixed(5)}&layer=${layer}&zoom=14`;
    },
  });
}

/** Fraction of a region's values that are no data (NaN). */
export function missingFraction(a: Float32Array): number {
  let n = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== a[i]) n++;
  return a.length ? n / a.length : 1;
}

/** Copy with no-data (NaN) replaced by the median of the valid values (neutral for the scan). */
export function fillMissing(a: Float32Array): Float32Array {
  const out = Float32Array.from(a), valid: number[] = [];
  const step = Math.max(1, Math.floor(a.length / 100000));
  for (let i = 0; i < a.length; i += step) if (a[i] === a[i]) valid.push(a[i]);
  valid.sort((x, y) => x - y);
  const med = valid.length ? valid[valid.length >> 1] : 0;
  for (let i = 0; i < out.length; i++) if (out[i] !== out[i]) out[i] = med;
  return out;
}

/** A patch worth embedding: all data present, not blank (no-data zeros or a flat area). */
export function informative(a: Float32Array): boolean {
  let n = 0, zeros = 0, sum = 0, sq = 0;
  for (let i = 0; i < a.length; i++) {
    const v = a[i];
    if (v !== v) return false;
    n++; sum += v; sq += v * v;
    if (v === 0) zeros++;
  }
  if (!n || zeros > 0.25 * n) return false;
  const m = sum / n;
  return sq / n - m * m > 1.5 * 1.5;
}
