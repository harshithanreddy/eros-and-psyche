# Results: RL co-op playtesters on three Eros & Psyche puzzles

10 environments x 5 training seeds, independent PPO pairs (Psyche blind, Eros omniscient + 4-6 signals),
warm-started from a scripted/solver-derived guide (see docs/deviations_from_plan.md). Every detector is scored
against exact ground truth from the BFS solvers. Raw tables: results/level{1,2,3}_report.md.
(Supersedes the 2-3 seed numbers in docs/level1_results.md and docs/level2_results.md.)

## 1. Do the agents depend on each other? (signal ablation, seed 0)

| level | normal | shuffled signals | no signals |
|---|---|---|---|
| L1 dark_palace_clean | 82.8% | 15.2% | 0% |
| L2 plates_clean | 99.4% | 2.4% | 0% |
| L3 box_clean | 98.4% | 5.0% | 0% |

For contrast, plain independent PPO on L1 (no warm start) scored ~24% and was unchanged by shuffled signals:
Psyche ignored Eros. The dependence above exists because of the warm-start convention.

## 2. Flaw detection vs exact ground truth (5 seeds)

| level | flaw | detector | TP | FP | FN | TN |
|---|---|---|---|---|---|---|
| L1 | solo-solvable | Psyche-alone success > 0.5 | 5 | 0 | 0 | 10 |
| L1 | shortcut | median length < 0.8 x intended | 5 | 0 | 0 | 10 |
| L2 | unsolvable | pair success < 5% in every seed | 1 | 0 | 0 | 3 (levels) |
| L2 | solo-solvable | Psyche-alone success > 0.5 | 5 | 0 | 0 | 15 |
| L2 | shortcut | median length < 0.8 x intended | 5 | 0 | 0 | 10 |
| L2 | softlock | recovery failure > 20% from random-walk starts | 5 | 0 | 0 | 10 |
| L3 | reward exploit | box opened in > 50% of episodes | 10 | 0 | 0 | 5 |
| L3 | cannot win | box-disabled pair success < 5% in every seed | 1 | 0 | 0 | 2 (levels) |

Key numbers: L1 clean pair success 0.77-0.82 sampled / 0.84-0.91 greedy (pit deaths are the failure mode);
Psyche-alone success clean 0.20-0.25, solo 1.00, shortcut 0.41-0.44. L2 recovery failure 0.003-0.030 (clean),
0.587-0.640 (softlock; solver exact value 0.577). L3 box rate exactly 0.0 (clean) and 1.0 (exploit, no-lever).

## 3. Incidents and fixes (keep for the write-up)

1. **Independent PPO could not learn signalling** (~24%, signals ignored); MAPPO critic did not help. Fixed by the
   guide warm start (a convention, not emergent communication).
2. **Observation-aliasing bug** in the first PPO implementation (stored observations shared memory with the live array).
   Fixed before the results above.
3. **Solver caught two of my level-design bugs**: the L3 "no lever" variant was solvable by riding through the door
   together; fixed with one-agent doorway + slam rules.
4. **Softlock false positive** on the clean L2 level (0.60) came from training only from the start state; fixed with
   exploring starts (30% random-walk resets).
5. **Training collapses**: one L2 softlock run learned (99%) then fell to 0%; the L3 box-disabled run for seed 3 scored
   0%. Neither was diagnosed. Because `box_exploit` reuses `box_clean`'s box-disabled run, that single failure produced
   two per-seed false positives for `cannot_win`; the all-seeds rule kept the level-level result correct.
6. **Unsolvable vs "failed to learn"**: a near-0% success detector cannot tell them apart; hence the all-seeds rule.
   In the exploit level, evaluating the normal pair with the box disabled fails (it forgot how to win); the box-disabled
   counterfactual had to be TRAINED.

## 4. Caveats

1. **Everything seeded is extreme.** Box rate is exactly 0.0 or 1.0 on all 15 L3 rows, unsolvable levels sit at exactly
   0%, shortcut gaps are large. No detector was tested near its threshold. Perfect scores are not accuracy estimates.
2. **Flaws and detectors were designed by the same person**, and several fixes (exploring starts, all-seeds rule,
   box-disabled training) were chosen after seeing a false positive on these same levels.
3. **The solver already gives every label on these tiny levels.** Agents confirm the solver; they do not find anything it
   cannot. The intended use case (levels too large for exact search) is NOT demonstrated here.
4. **Warm-start leakage.** The guide and Psyche's shaping come from level geometry / the solver. The exploit still
   emerged despite the guide teaching the intended play, which is evidence the PPO phase is not just imitating.
5. **Small design space.** 3 levels (L2 is a simplified plates-only version of the plan's Level 2), 1 grid per mechanic.
6. **Solo margin is thin on L1**: shortcut-level alone success (<= 0.44) vs threshold 0.5.
7. **Seeds vary training only**; recovery-test start states are shared across seeds (one RNG stream), so that column's
   seeds are not independent samples.
8. In the no-lever level, opening the box is rational (only positive outcome), so "takes box" there is correct by
   definition, not an independent exploit finding.

## 5. Suggested next experiments

- **Box-reward sweep** (e.g. 6, 8, 9, 10, 12): the solver says opening the box becomes optimal near reward ~9.2; do
  agents flip at the same point? That is the first test of a detector near its threshold.
- Human pairs on the three clean levels (needs the keyboard interface), comparing success and solution length.
- A level too large for exact BFS, where the agents would be the only labeller.
