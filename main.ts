// Nonogram solver: line DP propagation + deterministic backtracking search.
// Pure Node stdlib. Deterministic: the search budget is counted in work units,
// never by wall clock, and nothing reads the clock, the environment (beyond the
// kit's input/output directory variables) or any nondeterministic source.
// One run answers every instance under /input/<id>/puzzle.txt and writes
// /output/<id>/solution.txt ('#' filled, '.' empty, one line per row).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Global deterministic work budget, counted in line-solve calls. The whole set
// must finish well inside the 60 s wall on 1 CPU; this cap keeps the worst
// case bounded even if the scored set is harder than practice.
let work = 0;
const WORK_LIMIT = 800000;
// Per-puzzle cap: one hard puzzle must not starve the rest of the set.
// Puzzles are solved smallest-first, so the easy ones bank first.
const PER_PUZZLE_LIMIT = 180000;
// Probing gets at most this much work per puzzle: enough to collapse the
// puzzles where it bites (i005 needs ~77k), without letting it burn the
// whole per-puzzle budget on the big loose ones.
const PROBE_LIMIT = 100000;
let puzzleWorkStart = 0;

// Scratch buffers reused by the line DP routines, so a search that evaluates
// hundreds of thousands of lines does not allocate (and garbage-collect) a
// fresh table per line. Lines are at most 70 cells a side here; the buffers
// are sized generously (n <= 128, k <= 64) and every routine zeroes only the
// region it uses. None of the DP routines is re-entrant, so sharing is safe.
const SCRATCH_CELLS = 129 * 65;
const scratchF = new Uint8Array(SCRATCH_CELLS);
const scratchG = new Uint8Array(SCRATCH_CELLS);
const scratchP = new Uint8Array(SCRATCH_CELLS);
const scratchC = new Float64Array(SCRATCH_CELLS);
const scratchBad = new Int32Array(129);
const scratchCanE = new Uint8Array(129);
const scratchDiff = new Int32Array(130);

interface Puzzle {
  id: string;
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(id: string): Puzzle {
  const text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
  const lines = text.split('\n');
  if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
  const parts = lines[0].split(' ');
  const w = Number(parts[0]);
  const h = Number(parts[1]);
  const rows: number[][] = [];
  for (let r = 0; r < h; r++) {
    const s = lines[1 + r].trim();
    rows.push(s === '' ? [] : s.split(/\s+/).map(Number));
  }
  const cols: number[][] = [];
  for (let c = 0; c < w; c++) {
    const s = lines[1 + h + c].trim();
    cols.push(s === '' ? [] : s.split(/\s+/).map(Number));
  }
  return { id, w, h, rows, cols };
}

// Forward DP over a line, written into `out` (a scratch buffer): out[i *
// (k + 1) + b] is 1 when the first i cells can hold the first b blocks with
// cell i-1 empty (or i == 0), i.e. a block may start at i.
function forwardDP(clues: number[], known: Uint8Array, out: Uint8Array): Uint8Array {
  const n = known.length;
  const k = clues.length;
  const stride = k + 1;
  out.fill(0, 0, (n + 1) * stride);
  out[0] = 1;
  for (let i = 0; i < n; i++) {
    for (let b = 0; b <= k; b++) {
      if (out[i * stride + b] === 0) continue;
      // Cell i empty.
      if (known[i] !== FILLED) out[(i + 1) * stride + b] = 1;
      // Block b starts at i.
      if (b < k) {
        const L = clues[b];
        if (i + L <= n) {
          let ok = true;
          for (let j = i; j < i + L; j++) {
            if (known[j] === EMPTY) { ok = false; break; }
          }
          if (ok) {
            if (i + L === n) {
              out[n * stride + (b + 1)] = 1;
            } else if (known[i + L] !== FILLED) {
              out[(i + L + 1) * stride + (b + 1)] = 1;
            }
          }
        }
      }
    }
  }
  return out;
}

// Backward DP, written into `out` (a scratch buffer): out[i * stride + b]
// is 1 when the suffix [i, n) can hold blocks b..k-1 with cell i-1 empty
// (or i == 0), i.e. a block may start at i. A block placed at i needs the
// cell before it empty, like the forward DP's readiness, so the gap between
// consecutive blocks is real.
function backwardDP(clues: number[], known: Uint8Array, rangeFillable: (s: number, e: number) => boolean, out: Uint8Array): Uint8Array {
  const n = known.length;
  const k = clues.length;
  const stride = k + 1;
  out.fill(0, 0, (n + 1) * stride);
  out[n * stride + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let b = k; b >= 0; b--) {
      // Cell i empty.
      if (known[i] !== FILLED && out[(i + 1) * stride + b] === 1) out[i * stride + b] = 1;
      // Block b starts at i (cell i-1, the gap before it, must be empty).
      if (b < k && (i === 0 || known[i - 1] !== FILLED)) {
        const L = clues[b];
        if (i + L <= n && rangeFillable(i, i + L)) {
          if (i + L === n) {
            if (b + 1 === k) out[i * stride + b] = 1;
          } else if (known[i + L] !== FILLED && out[(i + L + 1) * stride + (b + 1)] === 1) {
            out[i * stride + b] = 1;
          }
        }
      }
    }
  }
  return out;
}

// Count the placements of a line consistent with its known cells, capped at
// cap + 1 (so a huge count costs no more than a small one to report). Same
// recurrence as the forward DP, with counts instead of booleans.
function countPlacements(clues: number[], known: Uint8Array, cap: number): number {
  work++;
  const n = known.length;
  const k = clues.length;
  const stride = k + 1;
  const cnt = scratchC;
  cnt.fill(0, 0, (n + 1) * stride);
  cnt[0] = 1;
  const add = (i: number, b: number, v: number): void => {
    const idx = i * stride + b;
    const s = cnt[idx] + v;
    cnt[idx] = s > cap ? cap + 1 : s;
  };
  for (let i = 0; i < n; i++) {
    for (let b = 0; b <= k; b++) {
      const v = cnt[i * stride + b];
      if (v === 0) continue;
      if (known[i] !== FILLED) add(i + 1, b, v);
      if (b < k) {
        const L = clues[b];
        if (i + L <= n) {
          let ok = true;
          for (let j = i; j < i + L; j++) {
            if (known[j] === EMPTY) { ok = false; break; }
          }
          if (ok) {
            if (i + L === n) add(n, b + 1, v);
            else if (known[i + L] !== FILLED) add(i + L + 1, b + 1, v);
          }
        }
      }
    }
  }
  return cnt[n * stride + k];
}

// Enumerate every placement of a line consistent with its known cells (each
// placement is the list of its blocks' start cells), or null when there are
// more than cap of them. The forward/backward tables prune dead branches.
function enumeratePlacements(clues: number[], known: Uint8Array, cap: number): number[][] | null {
  work++;
  const n = known.length;
  const k = clues.length;
  const stride = k + 1;
  const f = forwardDP(clues, known, scratchF);
  if (f[n * stride + k] === 0) return [];
  const bad = scratchBad;
  bad[0] = 0;
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (known[i] === EMPTY ? 1 : 0);
  const rangeFillable = (s: number, e: number): boolean => bad[e] - bad[s] === 0;
  const gb = backwardDP(clues, known, rangeFillable, scratchG);
  const g = (i: number, b: number): boolean => gb[i * stride + b] === 1;
  const results: number[][] = [];
  const starts: number[] = new Array(k);
  const rec = (b: number, pos: number): boolean => {
    if (results.length > cap) return false;
    if (b === k) {
      for (let j = pos; j < n; j++) {
        if (known[j] === FILLED) return true;
      }
      results.push(starts.slice());
      return true;
    }
    const L = clues[b];
    for (let s = pos; s + L <= n; s++) {
      // Gap region [pos, s) must be empty-able; once a filled cell enters
      // it, no larger s works either.
      let ok = true;
      for (let j = pos; j < s; j++) {
        if (known[j] === FILLED) { ok = false; break; }
      }
      if (!ok) break;
      if (!rangeFillable(s, s + L)) continue;
      if (s + L < n) {
        if (known[s + L] === FILLED) continue;
        if (!g(s + L + 1, b + 1)) continue;
      } else if (b + 1 !== k) {
        continue;
      }
      starts[b] = s;
      if (!rec(b + 1, s + L + 1)) return false;
    }
    return true;
  };
  rec(0, 0);
  return results.length > cap ? null : results;
}

interface LineResult {
  ok: boolean;
  // Indices of cells this call forces, with the value to set.
  forced: number[];
  forcedValue: number[];
}

// Solve one line: intersect every placement consistent with the known cells.
// Returns ok=false when no placement is consistent (contradiction).
function solveLine(clues: number[], known: Uint8Array): LineResult {
  work++;
  const n = known.length;
  const k = clues.length;
  const stride = k + 1;
  const f = forwardDP(clues, known, scratchF);
  if (f[n * stride + k] === 0) return { ok: false, forced: [], forcedValue: [] };

  // Prefix sums of "cannot be filled" for O(1) block-range checks.
  const bad = scratchBad;
  bad[0] = 0;
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (known[i] === EMPTY ? 1 : 0);
  const rangeFillable = (s: number, e: number): boolean => bad[e] - bad[s] === 0;

  const gb = backwardDP(clues, known, rangeFillable, scratchG);
  const g = (i: number, b: number): boolean => gb[i * stride + b] === 1;

  // The readiness tables above demand the cell before the split be empty,
  // which is too strict when a block ends exactly at the split: a placement
  // with cell i empty may have its last prefix block ending at i-1. So for
  // "can this cell be empty" queries, use the readiness-free versions:
  // Fany[i][b] = prefix [0, i) holds the first b blocks (cell i-1 may be
  // filled, i.e. block b-1 ends at i-1); Gany[i][b] = suffix [i, n) holds
  // blocks b..k-1, assuming the cell before i is empty (true at every use:
  // the split cell itself is empty there).
  const fAny = (i: number, b: number): boolean => {
    if (f[i * stride + b] === 1) return true;
    if (b === 0) return false;
    const L = clues[b - 1];
    if (i - L < 0) return false;
    return f[(i - L) * stride + (b - 1)] === 1 && rangeFillable(i - L, i);
  };
  const gAny = (i: number, b: number): boolean => {
    if (g(i, b)) return true;
    if (b >= k) return false;
    const L = clues[b];
    if (i + L > n || !rangeFillable(i, i + L)) return false;
    if (i + L === n) return b + 1 === k;
    return known[i + L] !== FILLED && g(i + L + 1, b + 1);
  };
  // Possibly-empty for cell i: some split of the blocks around an empty i.
  const possEmpty = (i: number): boolean => {
    if (known[i] === FILLED) return false;
    for (let b = 0; b <= k; b++) {
      if (fAny(i, b) && gAny(i + 1, b)) return true;
    }
    return false;
  };

  // For each (block, start), whether that block can sit there in some full
  // placement: prefix before it, the block itself, and the suffix after it.
  // placeable[b][s] flattened as b * (n + 1) + s, in scratchP.
  const placeable = scratchP;
  placeable.fill(0, 0, k * (n + 1));
  for (let b = 0; b < k; b++) {
    const L = clues[b];
    for (let s = 0; s + L <= n; s++) {
      if (f[s * stride + b] === 0) continue;
      if (!rangeFillable(s, s + L)) continue;
      if (s + L === n) {
        if (b + 1 === k) placeable[b * (n + 1) + s] = 1;
      } else if (known[s + L] !== FILLED && g(s + L + 1, b + 1)) {
        placeable[b * (n + 1) + s] = 1;
      }
    }
  }

  // Cover counts via a difference array over the placeable blocks: O(k*n)
  // instead of rescanning every block for every cell.
  const diff = scratchDiff;
  diff.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const L = clues[b];
    const base = b * (n + 1);
    for (let s = 0; s + L <= n; s++) {
      if (placeable[base + s]) { diff[s]++; diff[s + L]--; }
    }
  }
  // Possibly-empty per cell, computed once (O(n*k) total).
  const canE = scratchCanE;
  for (let i = 0; i < n; i++) canE[i] = possEmpty(i) ? 1 : 0;
  const forced: number[] = [];
  const forcedValue: number[] = [];
  let cover = 0;
  for (let i = 0; i < n; i++) {
    cover += diff[i];
    const possFilled = cover > 0;
    const pE = canE[i] === 1;
    if (known[i] === FILLED) {
      if (!possFilled) return { ok: false, forced: [], forcedValue: [] };
    } else if (known[i] === EMPTY) {
      if (!pE) return { ok: false, forced: [], forcedValue: [] };
    } else {
      if (!pE && !possFilled) return { ok: false, forced: [], forcedValue: [] };
      if (possFilled && !pE) { forced.push(i); forcedValue.push(FILLED); }
      else if (pE && !possFilled) { forced.push(i); forcedValue.push(EMPTY); }
    }
  }
  return { ok: true, forced, forcedValue };
}

// Propagate line solving to a fixpoint with a worklist: only lines touching a
// newly forced cell are re-solved. Returns false on contradiction. With a
// seed cell (seedRow, seedCol), only that row and column start dirty: a
// trial that sets one cell propagates from there, which is what probing
// needs to stay cheap.
function propagate(grid: Uint8Array, p: Puzzle, seedRow = -1, seedCol = -1): boolean {
  const w = p.w;
  const h = p.h;
  const rowDirty = new Uint8Array(h);
  const colDirty = new Uint8Array(w);
  if (seedRow < 0) { rowDirty.fill(1); colDirty.fill(1); }
  else { rowDirty[seedRow] = 1; colDirty[seedCol] = 1; }
  const line = new Uint8Array(Math.max(w, h));
  let guard = 0;
  for (;;) {
    let changed = false;
    for (let r = 0; r < h; r++) {
      if (!rowDirty[r]) continue;
      rowDirty[r] = 0;
      let unknowns = 0;
      for (let c = 0; c < w; c++) { line[c] = grid[r * w + c]; if (line[c] === UNKNOWN) unknowns++; }
      if (unknowns === 0) continue;
      const res = solveLine(p.rows[r], line.subarray(0, w));
      if (!res.ok) return false;
      for (let t = 0; t < res.forced.length; t++) {
        const c = res.forced[t];
        grid[r * w + c] = res.forcedValue[t];
        colDirty[c] = 1;
        changed = true;
      }
    }
    for (let c = 0; c < w; c++) {
      if (!colDirty[c]) continue;
      colDirty[c] = 0;
      let unknowns = 0;
      for (let r = 0; r < h; r++) { line[r] = grid[r * w + c]; if (line[r] === UNKNOWN) unknowns++; }
      if (unknowns === 0) continue;
      const res = solveLine(p.cols[c], line.subarray(0, h));
      if (!res.ok) return false;
      for (let t = 0; t < res.forced.length; t++) {
        const r = res.forced[t];
        grid[r * w + c] = res.forcedValue[t];
        rowDirty[r] = 1;
        changed = true;
      }
    }
    if (!changed) return true;
    if (++guard > 100000) return true;
  }
}

// Probing: for each unknown cell, try it filled and empty with propagation
// from that cell alone. A value that contradicts is ruled out; cells both
// trials agree on are set. Runs in passes until a pass sets too few cells
// to be worth another one, or the work budget (in line solves) runs out.
// Returns false on contradiction. The grid must already be propagated.
// A pass that sets almost nothing (like the big loose puzzles, where one
// pass sets a single cell) stops early, so probing costs little there;
// on puzzles where it bites (i005: one pass settles nearly everything) it
// collapses the search.
function probe(grid: Uint8Array, p: Puzzle, workBudget: number): boolean {
  const w = p.w;
  const total = grid.length;
  for (;;) {
    let unknownsBefore = 0;
    for (let i = 0; i < total; i++) if (grid[i] === UNKNOWN) unknownsBefore++;
    if (unknownsBefore === 0) return true;
    let setThisPass = 0;
    for (let cell = 0; cell < total; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work >= workBudget) return true;
      const r = (cell / w) | 0;
      const c = cell % w;
      const gF = grid.slice();
      gF[cell] = FILLED;
      const okF = propagate(gF, p, r, c);
      if (!okF) {
        grid[cell] = EMPTY;
        if (!propagate(grid, p, r, c)) return false;
        setThisPass++;
        continue;
      }
      const gE = grid.slice();
      gE[cell] = EMPTY;
      const okE = propagate(gE, p, r, c);
      if (!okE) {
        grid[cell] = FILLED;
        if (!propagate(grid, p, r, c)) return false;
        setThisPass++;
        continue;
      }
      // Both trials consistent: set the cells they agree on.
      let agreed = false;
      for (let i = 0; i < total; i++) {
        if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
          grid[i] = gF[i];
          agreed = true;
        }
      }
      if (agreed) {
        if (!propagate(grid, p)) return false;
        setThisPass++;
      }
      let anyU = false;
      for (let i = 0; i < total; i++) if (grid[i] === UNKNOWN) { anyU = true; break; }
      if (!anyU) return true;
    }
    // A pass that settles less than ~1% of the unknowns (and fewer than 8
    // cells) is not worth repeating.
    if (setThisPass < 8 && setThisPass * 100 < unknownsBefore) return true;
    if (setThisPass === 0) return true;
  }
}

// Pick the first unknown cell of the line (row or column) with the fewest
// unknown cells. Returns -1 when the grid is complete.
function pickCell(grid: Uint8Array, p: Puzzle): number {
  const w = p.w;
  const h = p.h;
  let bestCount = Infinity;
  let bestCell = -1;
  for (let r = 0; r < h; r++) {
    let count = 0;
    let first = -1;
    for (let c = 0; c < w; c++) {
      if (grid[r * w + c] === UNKNOWN) { count++; if (first < 0) first = r * w + c; }
    }
    if (count > 0 && count < bestCount) { bestCount = count; bestCell = first; }
  }
  for (let c = 0; c < w; c++) {
    let count = 0;
    let first = -1;
    for (let r = 0; r < h; r++) {
      if (grid[r * w + c] === UNKNOWN) { count++; if (first < 0) first = r * w + c; }
    }
    if (count > 0 && count < bestCount) { bestCount = count; bestCell = first; }
  }
  return bestCell;
}

const BRANCH_CAP = 64;

// Set every cell of one line from a placement: block cells filled, the rest
// empty.
function applyPlacement(grid: Uint8Array, p: Puzzle, isRow: boolean, idx: number, clues: number[], starts: number[]): void {
  const w = p.w;
  if (isRow) {
    for (let c = 0; c < w; c++) grid[idx * w + c] = EMPTY;
    for (let b = 0; b < clues.length; b++) {
      for (let c = starts[b]; c < starts[b] + clues[b]; c++) grid[idx * w + c] = FILLED;
    }
  } else {
    for (let r = 0; r < p.h; r++) grid[r * w + idx] = EMPTY;
    for (let b = 0; b < clues.length; b++) {
      for (let r = starts[b]; r < starts[b] + clues[b]; r++) grid[r * w + idx] = FILLED;
    }
  }
}

// Depth-first search with propagation at every node. Branches on the line
// with the fewest consistent placements, setting a whole line at once in
// deterministic order; falls back to guessing one cell when every line has
// more placements than the branch cap. Returns true when grid holds a full
// solution.
function search(grid: Uint8Array, p: Puzzle): boolean {
  if (work >= WORK_LIMIT) return false;
  if (work - puzzleWorkStart >= PER_PUZZLE_LIMIT) return false;
  if (!propagate(grid, p)) return false;
  const w = p.w;
  const h = p.h;
  const line = new Uint8Array(Math.max(w, h));
  let anyUnknown = false;
  let bestCount = BRANCH_CAP + 1;
  let bestIsRow = true;
  let bestIdx = -1;
  let bestClues: number[] = [];
  let bestKnown: Uint8Array | null = null;
  for (let r = 0; r < h; r++) {
    let unknowns = 0;
    for (let c = 0; c < w; c++) {
      line[c] = grid[r * w + c];
      if (line[c] === UNKNOWN) unknowns++;
    }
    if (unknowns === 0) continue;
    anyUnknown = true;
    const c = countPlacements(p.rows[r], line.subarray(0, w), BRANCH_CAP);
    if (c === 0) return false;
    if (c < bestCount) {
      bestCount = c;
      bestIsRow = true;
      bestIdx = r;
      bestClues = p.rows[r];
      bestKnown = line.slice(0, w);
    }
  }
  for (let cIdx = 0; cIdx < w; cIdx++) {
    let unknowns = 0;
    for (let r = 0; r < h; r++) {
      line[r] = grid[r * w + cIdx];
      if (line[r] === UNKNOWN) unknowns++;
    }
    if (unknowns === 0) continue;
    anyUnknown = true;
    const c = countPlacements(p.cols[cIdx], line.subarray(0, h), BRANCH_CAP);
    if (c === 0) return false;
    if (c < bestCount) {
      bestCount = c;
      bestIsRow = false;
      bestIdx = cIdx;
      bestClues = p.cols[cIdx];
      bestKnown = line.slice(0, h);
    }
  }
  if (!anyUnknown) return true;
  if (bestCount <= BRANCH_CAP && bestKnown !== null) {
    const placements = enumeratePlacements(bestClues, bestKnown, BRANCH_CAP);
    if (placements !== null) {
      if (placements.length === 0) return false;
      for (const starts of placements) {
        const child = grid.slice();
        applyPlacement(child, p, bestIsRow, bestIdx, bestClues, starts);
        if (search(child, p)) {
          grid.set(child);
          return true;
        }
        if (work >= WORK_LIMIT || work - puzzleWorkStart >= PER_PUZZLE_LIMIT) return false;
      }
      return false;
    }
  }
  // Fallback: guess one cell of the most constrained line, filled first.
  const cell = pickCell(grid, p);
  if (cell < 0) return true;
  for (const v of [FILLED, EMPTY]) {
    const child = grid.slice();
    child[cell] = v;
    if (search(child, p)) {
      grid.set(child);
      return true;
    }
    if (work >= WORK_LIMIT || work - puzzleWorkStart >= PER_PUZZLE_LIMIT) return false;
  }
  return false;
}

function gridToText(grid: Uint8Array, p: Puzzle): string {
  const lines: string[] = [];
  for (let r = 0; r < p.h; r++) {
    let s = '';
    for (let c = 0; c < p.w; c++) s += grid[r * p.w + c] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function solvePuzzle(p: Puzzle): Uint8Array {
  const grid = new Uint8Array(p.w * p.h);
  puzzleWorkStart = work;
  // Root probing first: on puzzles where single-cell trials bite it settles
  // nearly everything before any branching; where they don't, one
  // unproductive pass stops it early. Then the placement search finishes.
  if (propagate(grid, p)) {
    probe(grid, p, Math.min(puzzleWorkStart + PER_PUZZLE_LIMIT, puzzleWorkStart + PROBE_LIMIT));
  }
  search(grid, p);
  return grid;
}

function main(): void {
  const ids = readdirSync(INPUT).sort();
  const puzzles = ids.map(parsePuzzle);
  // Smallest first: bank the easy solves before spending budget on the big
  // puzzles, so a hard set still leaves every instance answered.
  puzzles.sort((a, b) => a.w * a.h - b.w * b.h);
  for (const p of puzzles) {
    const grid = solvePuzzle(p);
    mkdirSync(join(OUTPUT, p.id), { recursive: true });
    writeFileSync(join(OUTPUT, p.id, 'solution.txt'), gridToText(grid, p));
  }
}

main();
