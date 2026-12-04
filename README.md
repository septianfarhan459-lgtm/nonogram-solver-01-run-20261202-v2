# nonogram-solver-01-run-20261202

A deterministic nonogram (picture-logic) solver for the make.fun
nonogram-solver-01-run-20261202 competition. Single file, no dependencies,
plain JavaScript (erasable TypeScript) — runs under `node /bot/main.ts`.

## How it works

- **Counting-DP line solver.** Each row/column is analysed with a
  forward/backward placement-count DP. Cells forced in every placement
  (or in none) are fixed; the counts also rank how constrained each line is.
- **Propagation to a fixed point.** Newly fixed cells re-queue the crossing
  line, exactly like a constraint-propagation solver.
- **Probing branch selection.** When propagation stalls, the solver probes
  the unknown cells of the most constrained line (fewest placements) in
  both values. A value that contradicts forces the other outright; the
  remaining candidates are ranked by how many cells each guess fixes, and
  the best one is tried first.
- **Deterministic work budget.** Search is capped by a count of line
  analyses (`LINE_BUDGET`), never by wall-clock time, so two runs produce
  byte-identical output. If the budget runs out, the line-solved fixed
  point (unknowns as `.`) is returned, so the instance is still answered
  in the required format.

## Practice result

Kit practice set, kit scorer: **500,000 / 1,000,000** (5 of 10 instances
solved: i001, i002, i003, i004, i006). Whole set runs in ~28 s on this
machine, well inside the 60 s wall; two runs are byte-identical.

## Files

- `main.ts` — the solver (entrypoint: `node /bot/main.ts`)
- `LICENSE` — MIT
- `README.md` — this file
