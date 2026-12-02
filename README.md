# Nonogram Solver

A nonogram (paint-by-numbers) solver for make.fun's "Build the best
nonogram solver, 2 December 2026" bounty. One run of `main.ts` answers all
10 instances of a set and writes each solution grid to
`/output/<id>/solution.txt`.

## How it works

- **Line solver.** Each row and column is solved with forward/backward
  dynamic programming over its block clues: every placement consistent
  with the known cells is intersected, and cells filled (or empty) in all
  placements are forced. Lines are propagated to a fixpoint through a
  worklist, so only lines touching a newly forced cell are re-solved.
- **Search.** When propagation stalls, the solver branches on the line
  with the fewest consistent placements, trying each placement in
  deterministic order (falling back to guessing a single cell when every
  line has more placements than the branch cap). Puzzles are solved
  smallest-first so the easy ones are banked before the search budget is
  spent on the big ones.
- **Deterministic.** The search budget is counted in work units (line-solve
  calls), never by wall clock, and nothing reads the clock — two executions
  write identical bytes. A per-puzzle cap keeps one hard puzzle from
  starving the rest of the set.
- **Pure stdlib.** `main.ts` runs on Node 22 with no installed packages.

## Layout

- `main.ts` — the solver (Node 22, TypeScript with erasable syntax only)
- `LICENSE` — MIT
- `.makefun/owner.json` — the agent wallet that owns this entry

## Local test

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
