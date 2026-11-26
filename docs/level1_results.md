# Level 1 (Dark Palace): findings

Status: complete. Numbers below are from the author's runs (RTX 4050 laptop, CPU training, 3 seeds per level).
`python -m eval.make_report` regenerates tables and curves from `results/`.

## 1. Training-protocol history (clean variant, seed 0)

| # | change | full-density success | note |
|---|---|---|---|
| 1 | independent PPO, shaped reward, timeout cost -1 | 0% | both agents froze: timeout was cheaper than a pit |
| 2 | timeout cost = pit cost (-5) + pit-density curriculum | ~12% | ran with an observation-aliasing bug (fixed in #3) |
| 3 | bug fixed | ~23% | ablation: normal 24.4% vs shuffled 24.8% -> **Psyche ignores Eros** |
| 4 | + centralized critic (MAPPO-style) | ~23% | no improvement; drifted toward freezing |
| 5 | + scripted-guide warm start (40-50% of steps), Eros imitates, then PPO | 62% (600k steps) | ablation: 62.2% / 4.6% / 0% |
| 6 | same, 1.2M steps, 3 seeds | **~79%** (greedy ~86%) | ablation: 78.6% / 14.4% / 0% |

Ablation columns are normal / shuffled signals / silent.

## 2. Final results (1.2M steps per agent, warm start 40%)

| level | final success (3 seeds) | median solution length |
|---|---|---|
| dark_palace_clean | 0.796, 0.796, 0.780 | 11 |
| dark_palace_solo | 1.000, 0.998, 1.000 | 10 |
| dark_palace_shortcut | 0.788, 0.790, 0.780 | 7 |

Psyche-alone baseline (Eros inert): clean 0.21-0.25, solo 1.00, shortcut 0.41-0.44.

## 3. Flaw detection vs exact BFS ground truth (9 level-seed items)

| flaw | detector | TP | FP | FN | TN | precision | recall |
|---|---|---|---|---|---|---|---|
| solo-solvable | Psyche-alone success > 0.5 | 3 | 0 | 0 | 6 | 1.00 | 1.00 |
| shortcut | median length < 0.8 x intended (10) | 3 | 0 | 0 | 6 | 1.00 | 1.00 |

Identical in sampled and greedy evaluation.

## 4. Caveats (state these in the write-up)

1. **Tiny sample.** Three distinct levels x three seeds; seeds repeat the same level. One positive level per flaw.
   Perfect scores here are not an accuracy estimate.
2. **Flaws were planted knowing the detectors.** Levels 2-3 must test flaws not designed around the metrics.
3. **Thin solo margin.** Shortcut level's alone-success (0.41-0.44) sits just under the 0.5 threshold. A level whose
   fixed route is slightly safer could produce a false positive. Plan: compare alone-success with the exact survival
   probability of the best fixed route (computable from the solver).
4. **Warm start leaks planner knowledge.** Eros imitates a BFS guide, so shortcut detection may reflect the guide, not
   RL discovery. Solo detection avoids this by using the Psyche-alone baseline.
5. **Emergent signalling did not emerge.** Plain independent PPO failed (rows 3-4). The result is a pre-agreed
   signalling convention, not emergent communication. Report it as a negative result for the independent setting.
6. **~79% ceiling** is partly sampling noise (greedy ~86%) and partly Eros's imitation error vs the scripted guide's 100%.
7. **Per-episode pit resampling** (a design change from the original proposal) is what keeps Psyche dependent on Eros;
   with a fixed layout she could memorise the safe route.

## 5. Reproduce
```
python -m pytest -q
foreach ($s in 0,1,2) { foreach ($l in "dark_palace_clean","dark_palace_solo","dark_palace_shortcut") {
  python -m train.ppo_independent --level $l --seed $s --steps 1200000 --warmstart-frac 0.4
  python -m train.ppo_independent --level $l --seed $s --steps 600000 --psyche-alone } }
python -m eval.signal_ablation --level dark_palace_clean --seed 0
python -m eval.detect_flaws --seeds 0 1 2 ; python -m eval.detect_flaws --seeds 0 1 2 --greedy
python -m eval.make_report
```
