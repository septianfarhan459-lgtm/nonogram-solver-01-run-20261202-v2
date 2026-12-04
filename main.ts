// Nonogram solver, written from the kit spec (RULES.txt / competition.yaml).
// Design, derived from the spec:
//  1. Exact counting-DP line solving (a line's cells forced in every
//     completion are fixed), propagated to a fixed point over all rows and
//     columns.
//  2. Probing: for an unknown cell, try each value with full propagation; a
//     value that contradicts forces the other value. Applied to every
//     unknown cell in passes at the root until no more cells are forced
//     (full probing collapses some puzzles almost entirely), and lightly
//     inside every DFS node. Propagation is seeded from the changed cell's
//     row and column, so a probe costs only its cascade, not a full pass.
//  3. Deterministic DFS that branches on a single well-chosen cell (the most
//     balanced unknown cell among the completions of the few most-constrained
//     lines) when propagation and probing stall, with a light probing pass
//     inside every DFS node so each guess can cascade.
// Work is budgeted by node and probe counts, never by the wall clock, so two
// runs write identical bytes. DP tables reuse module-level scratch buffers
// so a propagation step allocates nothing.
// Input: /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR). Output:
// /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR), '#' filled, '.' empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgets, per puzzle, scaled by puzzle area.
const NODE_BASE = 300;
const NODE_PER_CELL = 0.3;
const NODE_CAP = 1500;
const ROOT_PROBES_PER_PASS = 100000;
const ROOT_PROBE_PASSES = 4;
// Probes spent inside one DFS node (light probing after each guess).
const DFS_PROBES_PER_NODE = 4;
// Only the few most-constrained lines are enumerated when branching.
const BRANCH_LINES = 6;
// Enumerate at most this many completions of a line when branching.
const ENUM_CAP = 33;

type Clue = number[];

interface Puzzle {
  w: number;
  h: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const clueAt = (i: number): Clue => {
    const t = (lines[i] ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let r = 0; r < h!; r++) rows.push(clueAt(1 + r));
  for (let c = 0; c < w!; c++) cols.push(clueAt(1 + h! + c));
  return { w: w!, h: h!, rows, cols };
}

// ---- exact line solving by counting DP ------------------------------------
// Scratch buffers, reused across calls (single-threaded; no reentrancy).
let fBuf = new Float64Array(0);
let bBuf = new Float64Array(0);
let emptyPrefBuf = new Int32Array(0);
let knownBuf = new Int8Array(0);
let forcedBuf = new Int8Array(0);

function ensureScratch(n: number, m: number): void {
  const need = (m + 1) * (n + 1);
  if (fBuf.length < need) {
    fBuf = new Float64Array(need * 2);
    bBuf = new Float64Array(need * 2);
  }
  if (emptyPrefBuf.length < n + 1) emptyPrefBuf = new Int32Array((n + 1) * 2);
  if (knownBuf.length < n) knownBuf = new Int8Array(n * 2);
  if (forcedBuf.length < n) forcedBuf = new Int8Array(n * 2);
}

// For one line of length n with block clues and known cells (-1 unknown,
// 0 empty, 1 filled), count completions (capped at 2) and fill `forced`
// with the cells that take the same value in every completion (-1 = free).
// Returns the completion count capped at 2, or 0 when no completion exists.
function solveLine(n: number, clue: Clue, known: Int8Array, forced: Int8Array): number {
  const m = clue.length;
  ensureScratch(n, m);
  const stride = n + 1;
  const f = fBuf;
  const b = bBuf;
  const emptyPref = emptyPrefBuf;
  for (let i = 0; i <= m; i++) {
    f[i * stride] = 0;
    b[i * stride] = 0;
  }
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i]! + (known[i] === 0 ? 1 : 0);
  const rangeHasEmpty = (a: number, c: number): boolean => emptyPref[c]! - emptyPref[a]! > 0;

  // f[k][i]: ways (cap 2) to place the first k blocks inside the first i cells.
  f[0] = 1;
  for (let i = 1; i <= n; i++) f[i] = known[i - 1] !== 1 ? f[i - 1]! : 0;
  for (let k = 1; k <= m; k++) {
    const len = clue[k - 1]!;
    const row = k * stride;
    const prev = (k - 1) * stride;
    for (let i = 1; i <= n; i++) {
      let ways = 0;
      if (known[i - 1] !== 1) ways += f[row + i - 1]!;
      const s = i - len;
      if (s >= 0 && !rangeHasEmpty(s, i)) {
        if (s === 0) {
          if (k === 1) ways += 1;
        } else if (known[s - 1] !== 1) {
          ways += f[prev + s - 1]!;
        }
      }
      f[row + i] = ways > 2 ? 2 : ways;
    }
  }
  // b[k][i]: ways (cap 2) to place the last k blocks inside cells i..n-1.
  b[n] = 1;
  for (let i = n - 1; i >= 0; i--) b[i] = known[i] !== 1 ? b[i + 1]! : 0;
  for (let k = 1; k <= m; k++) {
    const len = clue[m - k]!;
    const row = k * stride;
    const prev = (k - 1) * stride;
    for (let i = n - 1; i >= 0; i--) {
      let ways = 0;
      if (known[i] !== 1) ways += b[row + i + 1]!;
      const e = i + len;
      if (e <= n && !rangeHasEmpty(i, e)) {
        if (e === n) {
          if (k === 1) ways += 1;
        } else if (known[e] !== 1) {
          ways += b[prev + e + 1]!;
        }
      }
      b[row + i] = ways > 2 ? 2 : ways;
    }
  }

  const total = f[m * stride + n]!;
  if (total === 0) return 0;

  for (let i = 0; i < n; i++) {
    if (known[i] !== -1) {
      forced[i] = known[i];
      continue;
    }
    // Can cell i be empty? Some split of blocks before/after it.
    let canEmpty = false;
    for (let k = 0; k <= m; k++) {
      if (f[k * stride + i]! > 0 && b[(m - k) * stride + i + 1]! > 0) {
        canEmpty = true;
        break;
      }
    }
    // Can cell i be filled? Some block j covering i with valid sides.
    let canFill = false;
    for (let j = 0; j < m && !canFill; j++) {
      const len = clue[j]!;
      for (let s = i - len + 1; s <= i; s++) {
        const e = s + len;
        if (s < 0 || e > n) continue;
        if (rangeHasEmpty(s, e)) continue;
        const pre = s === 0 ? (j === 0 ? 1 : 0) : known[s - 1] !== 1 ? f[j * stride + s - 1]! : 0;
        if (pre === 0) continue;
        const post = e === n ? (j === m - 1 ? 1 : 0) : known[e] !== 1 ? b[(m - 1 - j) * stride + e + 1]! : 0;
        if (post > 0) {
          canFill = true;
          break;
        }
      }
    }
    if (canFill && !canEmpty) forced[i] = 1;
    else if (canEmpty && !canFill) forced[i] = 0;
    else if (!canFill && !canEmpty) return 0; // inconsistent with total>0; be safe
    else forced[i] = -1;
  }
  return total;
}

// Enumerate a line's completions (up to `cap`) as bit arrays, consistent
// with `known`. Used only to judge how ambiguous a line is when branching.
function enumerateLine(n: number, clue: Clue, known: Int8Array, cap: number): number[][] {
  const out: number[][] = [];
  const cur = new Array<number>(n).fill(0);
  const rec = (pos: number, bi: number): void => {
    if (out.length >= cap) return;
    if (bi === clue.length) {
      for (let i = pos; i < n; i++) {
        if (known[i] === 1) return;
        cur[i] = 0;
      }
      out.push(cur.slice());
      return;
    }
    const len = clue[bi]!;
    // Minimum space the remaining blocks need after this one.
    let rest = 0;
    for (let j = bi + 1; j < clue.length; j++) rest += clue[j]! + 1;
    for (let s = pos; s + len + rest <= n; s++) {
      // Cells pos..s-1 must be empty; a filled cell there blocks every start.
      let blocked = false;
      for (let i = pos; i < s; i++) {
        if (known[i] === 1) {
          blocked = true;
          break;
        }
      }
      if (blocked) break;
      // The block itself must not cover a known-empty cell.
      let bad = false;
      for (let i = s; i < s + len; i++) {
        if (known[i] === 0) {
          bad = true;
          break;
        }
      }
      if (bad) {
        // A filled cell at the block's start rules out every later start too
        // (it would sit in the empty prefix); otherwise keep scanning.
        if (known[s] === 1) break;
        continue;
      }
      // The separator cell after the block must not be filled.
      if (s + len < n && known[s + len] === 1) continue;
      for (let i = pos; i < s; i++) cur[i] = 0;
      for (let i = s; i < s + len; i++) cur[i] = 1;
      if (s + len < n) cur[s + len] = 0;
      rec(s + len + 1, bi + 1);
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// ---- propagation ----------------------------------------------------------
class Board {
  w: number;
  h: number;
  rows: Clue[];
  cols: Clue[];
  g: Int8Array; // -1 unknown, 0 empty, 1 filled
  unknown: number;

  constructor(p: Puzzle) {
    this.w = p.w;
    this.h = p.h;
    this.rows = p.rows;
    this.cols = p.cols;
    this.g = new Int8Array(p.w * p.h).fill(-1);
    this.unknown = p.w * p.h;
  }

  clone(): Board {
    const b = Object.create(Board.prototype) as Board;
    b.w = this.w;
    b.h = this.h;
    b.rows = this.rows;
    b.cols = this.cols;
    b.g = this.g.slice();
    b.unknown = this.unknown;
    return b;
  }

  rowCells(r: number, out: Int8Array): void {
    for (let c = 0; c < this.w; c++) out[c] = this.g[r * this.w + c]!;
  }

  colCells(c: number, out: Int8Array): void {
    for (let r = 0; r < this.h; r++) out[r] = this.g[r * this.w + c]!;
  }

  // Propagate line solving to a fixed point. Returns false on contradiction.
  // With a seed cell (sr, sc), only its row and column start dirty: a probe
  // or a single guess can only change the cascade from those two lines, so
  // re-solving every line would be wasted work. With no seed, all lines
  // start dirty (the root call).
  propagate(sr = -1, sc = -1): boolean {
    ensureScratch(Math.max(this.w, this.h), 0);
    const rowKnown = knownBuf;
    const rowForced = forcedBuf;
    const rowDirty = new Uint8Array(this.h);
    const colDirty = new Uint8Array(this.w);
    const rowQ: number[] = [];
    const colQ: number[] = [];
    if (sr < 0) {
      for (let r = 0; r < this.h; r++) {
        rowDirty[r] = 1;
        rowQ.push(r);
      }
      for (let c = 0; c < this.w; c++) {
        colDirty[c] = 1;
        colQ.push(c);
      }
    } else {
      rowDirty[sr] = 1;
      rowQ.push(sr);
      colDirty[sc] = 1;
      colQ.push(sc);
    }
    while (rowQ.length > 0 || colQ.length > 0) {
      while (rowQ.length > 0) {
        const r = rowQ.pop()!;
        rowDirty[r] = 0;
        this.rowCells(r, rowKnown);
        const total = solveLine(this.w, this.rows[r]!, rowKnown, rowForced);
        if (total === 0) return false;
        for (let c = 0; c < this.w; c++) {
          const v = rowForced[c]!;
          if (v !== -1 && this.g[r * this.w + c] === -1) {
            this.g[r * this.w + c] = v;
            this.unknown--;
            if (!colDirty[c]) {
              colDirty[c] = 1;
              colQ.push(c);
            }
          }
        }
      }
      while (colQ.length > 0) {
        const c = colQ.pop()!;
        colDirty[c] = 0;
        this.colCells(c, rowKnown);
        const total = solveLine(this.h, this.cols[c]!, rowKnown, rowForced);
        if (total === 0) return false;
        for (let r = 0; r < this.h; r++) {
          const v = rowForced[r]!;
          if (v !== -1 && this.g[r * this.w + c] === -1) {
            this.g[r * this.w + c] = v;
            this.unknown--;
            if (!rowDirty[r]) {
              rowDirty[r] = 1;
              rowQ.push(r);
            }
          }
        }
      }
    }
    return true;
  }
}

// ---- probing --------------------------------------------------------------
// Probe outcome codes.
const PROBE_NONE = 0;
const PROBE_PROGRESS = 1;
const PROBE_SOLVED = 2;
const PROBE_CONTRADICTION = -1;

// Try both values of up to `maxProbes` unknown cells (most-constrained
// first); a value that contradicts forces the other value in `b`. Mutates
// `b` (and propagates it). Returns a PROBE_* code.
function probePass(b: Board, maxProbes: number): number {
  const rowUnk = new Int32Array(b.h);
  const colUnk = new Int32Array(b.w);
  for (let r = 0; r < b.h; r++) {
    for (let c = 0; c < b.w; c++) {
      if (b.g[r * b.w + c] === -1) {
        rowUnk[r]++;
        colUnk[c]++;
      }
    }
  }
  const cands: number[] = [];
  for (let i = 0; i < b.g.length; i++) {
    if (b.g[i] === -1) cands.push(i);
  }
  cands.sort((a, c) => {
    const pa = Math.min(rowUnk[(a / b.w) | 0]!, colUnk[a % b.w]!);
    const pc = Math.min(rowUnk[(c / b.w) | 0]!, colUnk[c % b.w]!);
    return pa - pc || a - c;
  });
  let progress = false;
  let probes = 0;
  for (const idx of cands) {
    if (probes >= maxProbes) break;
    if (b.g[idx] !== -1) continue;
    probes++;
    // Try filled.
    const tr = (idx / b.w) | 0;
    const tc = idx % b.w;
    let child = b.clone();
    child.g[idx] = 1;
    child.unknown--;
    if (!child.propagate(tr, tc)) {
      b.g[idx] = 0;
      b.unknown--;
      progress = true;
      if (!b.propagate(tr, tc)) return PROBE_CONTRADICTION;
      if (b.unknown === 0) return PROBE_SOLVED;
      continue;
    }
    if (child.unknown === 0) {
      b.g.set(child.g);
      b.unknown = 0;
      return PROBE_SOLVED;
    }
    // Try empty.
    child = b.clone();
    child.g[idx] = 0;
    child.unknown--;
    if (!child.propagate(tr, tc)) {
      b.g[idx] = 1;
      b.unknown--;
      progress = true;
      if (!b.propagate(tr, tc)) return PROBE_CONTRADICTION;
      if (b.unknown === 0) return PROBE_SOLVED;
      continue;
    }
    if (child.unknown === 0) {
      b.g.set(child.g);
      b.unknown = 0;
      return PROBE_SOLVED;
    }
  }
  return progress ? PROBE_PROGRESS : PROBE_NONE;
}

// ---- DFS ------------------------------------------------------------------
// Pick a branching cell: the most balanced unknown cell among the
// completions of the few most-constrained lines (fewest unknown cells).
// Returns [index, tryFilledFirst], or null.
function pickBranch(b: Board): [number, boolean] | null {
  ensureScratch(Math.max(b.w, b.h), 0);
  const known = knownBuf;
  // Rank every line with unknown cells by its unknown count (cheapest scan).
  const ranked: { isRow: boolean; li: number; n: number; clue: Clue; unk: number }[] = [];
  for (let r = 0; r < b.h; r++) {
    let unk = 0;
    for (let c = 0; c < b.w; c++) if (b.g[r * b.w + c] === -1) unk++;
    if (unk > 0) ranked.push({ isRow: true, li: r, n: b.w, clue: b.rows[r]!, unk });
  }
  for (let c = 0; c < b.w; c++) {
    let unk = 0;
    for (let r = 0; r < b.h; r++) if (b.g[r * b.w + c] === -1) unk++;
    if (unk > 0) ranked.push({ isRow: false, li: c, n: b.h, clue: b.cols[c]!, unk });
  }
  ranked.sort((a, c) => a.unk - c.unk || (a.isRow === c.isRow ? a.li - c.li : a.isRow ? -1 : 1));
  let best: { idx: number; filled: boolean; score: number } | null = null;
  for (const L of ranked.slice(0, BRANCH_LINES)) {
    if (L.isRow) b.rowCells(L.li, known);
    else b.colCells(L.li, known);
    const comps = enumerateLine(L.n, L.clue, known, ENUM_CAP + 1);
    if (comps.length < 2) continue;
    for (let i = 0; i < L.n; i++) {
      if (known[i] !== -1) continue;
      let filled = 0;
      for (const comp of comps) filled += comp[i]!;
      const minority = Math.min(filled, comps.length - filled);
      // Prefer a near-even split, then a smaller completion set (more info).
      const score = minority * 100 - comps.length;
      const idx = L.isRow ? L.li * b.w + i : i * b.w + L.li;
      if (best === null || score > best.score) {
        best = { idx, filled: filled * 2 >= comps.length, score };
      }
    }
  }
  if (best !== null) return [best.idx, best.filled];
  // Fallback: first unknown cell, filled first.
  for (let i = 0; i < b.g.length; i++) {
    if (b.g[i] === -1) return [i, true];
  }
  return null;
}

let nodesUsed = 0;
let nodeLimit = 0;

function dfs(b: Board, sr = -1, sc = -1): Board | null {
  if (!b.propagate(sr, sc)) return null;
  if (b.unknown === 0) return b;
  if (nodesUsed >= nodeLimit) return null;
  // Light probing at this node: a guess often makes a few cells provable,
  // which cascades through propagation. Counts against the node budget.
  nodesUsed++;
  const pr = probePass(b, DFS_PROBES_PER_NODE);
  if (pr === PROBE_SOLVED) return b;
  if (pr === PROBE_CONTRADICTION) return null;
  if (pr === PROBE_PROGRESS) {
    if (!b.propagate(sr, sc)) return null;
    if (b.unknown === 0) return b;
  }
  if (nodesUsed >= nodeLimit) return null;
  nodesUsed++;
  const branch = pickBranch(b);
  if (branch === null) return null;
  const [idx, filledFirst] = branch;
  for (const v of filledFirst ? [1, 0] : [0, 1]) {
    const child = b.clone();
    child.g[idx] = v;
    child.unknown--;
    const solved = dfs(child, (idx / b.w) | 0, idx % b.w);
    if (solved !== null) return solved;
    if (nodesUsed >= nodeLimit) return null;
  }
  return null;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const board = new Board(p);
  nodeLimit = nodesUsed + Math.min(NODE_CAP, NODE_BASE + Math.floor(NODE_PER_CELL * p.w * p.h));
  // Root phase: propagate, then probe in passes until nothing is forced.
  let solved: Board | null = null;
  if (board.propagate()) {
    if (board.unknown === 0) {
      solved = board;
    } else {
      for (let pass = 0; pass < ROOT_PROBE_PASSES; pass++) {
        const res = probePass(board, ROOT_PROBES_PER_PASS);
        if (res === PROBE_SOLVED) {
          solved = board;
          break;
        }
        if (res === PROBE_CONTRADICTION || res === PROBE_NONE) break;
      }
    }
  }
  if (solved === null && board.unknown > 0) {
    solved = dfs(board);
  }
  const g = solved !== null ? solved.g : board.g;
  // Any cell still unknown becomes empty: a valid-format grid (0 points if
  // wrong, but the instance stays answered).
  const out = new Int8Array(g.length);
  for (let i = 0; i < g.length; i++) out[i] = g[i] === 1 ? 1 : 0;
  return out;
}

function verify(p: Puzzle, g: Int8Array): boolean {
  const lineOk = (n: number, clue: Clue, get: (i: number) => number): boolean => {
    const blocks: number[] = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === 1) run++;
      else if (run > 0) {
        blocks.push(run);
        run = 0;
      }
    }
    if (run > 0) blocks.push(run);
    if (blocks.length !== clue.length) return false;
    for (let i = 0; i < blocks.length; i++) if (blocks[i] !== clue[i]) return false;
    return true;
  };
  for (let r = 0; r < p.h; r++) {
    if (!lineOk(p.w, p.rows[r]!, (c) => g[r * p.w + c]!)) return false;
  }
  for (let c = 0; c < p.w; c++) {
    if (!lineOk(p.h, p.cols[c]!, (r) => g[r * p.w + c]!)) return false;
  }
  return true;
}

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  for (const id of ids) {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    const g = solvePuzzle(p);
    const ok = verify(p, g);
    const lines: string[] = [];
    for (let r = 0; r < p.h; r++) {
      let s = '';
      for (let c = 0; c < p.w; c++) s += g[r * p.w + c] === 1 ? '#' : '.';
      lines.push(s);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), lines.join('\n') + '\n');
    if (!ok) {
      // Best effort already written; nothing else to do for this instance.
    }
  }
}

main();
