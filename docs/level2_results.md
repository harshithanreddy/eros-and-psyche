# Level 2 (The Trials, plates & doors): findings

Numbers are from the author's runs (CPU training, 1.2M steps/agent, warm start 40%, `--explore-starts 0.3`, 2 seeds).
`python -m eval.make_report` regenerates tables and curves from `results/`.

## 1. Variants and exact ground truth (solver/plate_solver.py)

| variant | seeded flaw | solvable | optimal steps | unwinnable reachable states | Psyche solo |
|---|---|---|---|---|---|
| plates_clean | none | yes | 14 | 0 | no |
| plates_bypass | wall gap beside the door | yes | 8 | 0 | **yes** |
| plates_unsolvable | second plate missing | **no** | - | all | no |
| plates_softlock | one-way pocket beside Eros's start | yes | 14 | **116** | no |

## 2. Trained agents (2 seeds)

| level | pair success | median length | Psyche-alone success | recovery failure | solver unwinnable fraction |
|---|---|---|---|---|---|
| clean | 0.987, 0.997 | 14, 14 | 0.0, 0.0 | 0.01, 0.03 | 0.000 |
| bypass | 1.0, 1.0 | 8, 8 | 1.0, 1.0 | 0.00, 0.00 | 0.000 |
| unsolvable | 0.0, 0.0 | - | 0.0, 0.0 | - | 1.000 |
| softlock | 0.983, 1.0 | 15, 17 | 0.0, 0.0 | 0.603, 0.603 | 0.577 |

Signal ablation on plates_clean (earlier checkpoint, trained WITHOUT exploring starts; rerun it for the final
checkpoint): normal 99.2% / shuffled 1.2% / silent 0%.

## 3. Detection vs exact solver

| flaw | detector | unit | TP | FP | FN | TN |
|---|---|---|---|---|---|---|
| unsolvable | pair success < 5% in every seed | 4 levels | 1 | 0 | 0 | 3 |
| solo | Psyche-alone success > 50% | 8 level-seeds | 2 | 0 | 0 | 6 |
| shortcut | median length < 0.8 x intended (14) | 6 level-seeds | 2 | 0 | 0 | 4 |
| softlock | recovery failure > 20% from random-walk starts | 6 level-seeds | 2 | 0 | 0 | 4 |

## 4. What went wrong first (keep for the write-up)

1. **Softlock false positive on the clean level (recovery failure 0.60 vs solver 0.0).** The pair had been trained
   only from the start state and failed from off-path states. Fixed with exploring starts (random-walk resets for 30%
   of training episodes); clean then fell to 0.01-0.03.
2. **Unsolvable false positive.** One softlock run learned (99% success by ~56k steps) and then collapsed to 100%
   timeouts by the end of training. A "success near 0" detector cannot tell an unsolvable level from a training
   collapse, so the rule became "every seed fails". The collapse was not diagnosed: the log was overwritten by the
   retrain, and the retrained runs did not collapse. Treat as an open stability issue.

## 5. Caveats

1. Two seeds per level; the plan calls for five. Perfect scores on 4-8 items are not accuracy estimates.
2. The exploring-starts fix was chosen after seeing the false positive, on the same four levels it is scored on, so
   the Level 2 numbers are optimistic.
3. The softlock detector tracks the solver: the pair fails ~exactly where the solver says states are unwinnable. It
   shows the agents agree with the solver, not that they find anything the solver cannot.
4. The recovery column uses one shared RNG stream, so both seeds are tested on identical start states (hence the
   identical 0.603). Seeds are not independent samples for that column.
5. The warm-start guide and Psyche's shaping are derived from level geometry / the solver, leaking planner knowledge.
6. plates_bypass is simultaneously a solo-solvable and a shortcut positive (8 < 14).
7. This is a simplified Level 2 (see docs/deviations_from_plan.md).
