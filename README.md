# psyche-playtesters

Multi-agent RL as automated co-op playtesters. Asymmetric two-player puzzles themed on Eros & Psyche.
See the project plan for the full proposal. This repo currently covers **Week 1: Level 1 (The Dark Palace)**.

## Setup (Windows/Linux, Python 3.10+)
```
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
python -m pytest -q                                  # should print 8 passed
```
The RTX 4050 is not needed: the nets are tiny and the env is the bottleneck, so train on CPU.
(For torch on CPU only: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.)

## Run
```
python -m solver.bfs                       # ground-truth flaw labels for every level variant
python -m scripts.scripted_pair            # scripted Eros+Psyche solve every layout
python -m scripts.make_gif dark_palace_clean
python -m eval.baselines                   # random-pair baseline
python -m train.ppo_independent --level dark_palace_clean --seed 0 --steps 600000
```

## Level 1 design
- 8x8 grid. Psyche is blind: own (x,y), 4 wall-touch flags, last Eros signal. Eros sees everything and emits a move + a signal in {0..3}.
- `F` tiles are pit candidates, **resampled every episode**, so Psyche cannot memorise a safe path. (A fixed layout would let a blind agent learn it by dying, silently removing the dependency on Eros.)
- Variants and ground truth (from `solver/bfs.py`):

| variant | seeded flaw | solo_solvable | geometric min steps | intended |
|---|---|---|---|---|
| dark_palace_clean | none | False | 10 | 10 |
| dark_palace_solo | pit-free corridor | **True** | 10 | 10 |
| dark_palace_shortcut | wall gap at (2,4) | False | **6** | 10 |

- Random pair: ~0.05% success, ~99% pit. Pure sparse reward will not train, so `--shaping 1.0` (potential-based, identical across variants) is on by default.

## Training protocol (what actually worked)
Independent PPO alone does not learn to use Eros's signals: ~24% success, and success is unchanged when
signals are shuffled (`eval/signal_ablation.py`). With `--warmstart-frac 0.4` (scripted BFS-guide Eros for
the first 40% of steps, Eros net imitates it, then plain PPO) success is ~79% and drops to ~14% with shuffled
signals and 0% with none, so Psyche genuinely listens. Caveat: the warm start leaks planner knowledge.

```
# paired agents (3 levels x 3 seeds)
python -m train.ppo_independent --level dark_palace_clean --seed 0 --steps 1200000 --warmstart-frac 0.4
# solo baseline: Psyche alone, Eros inert
python -m train.ppo_independent --level dark_palace_clean --seed 0 --steps 600000 --psyche-alone
# score detectors against BFS ground truth
python -m eval.detect_flaws --seeds 0 1 2
```

Results write-up: `docs/level1_results.md`. Regenerate tables/figure: `python -m eval.make_report`.

## Level 2: The Trials (plates & doors)
`envs/plate_rules.py` is the single source of physics shared by the env and the exact solver
(`solver/plate_solver.py`). Momentary plates, OR-doors, one-way gates; door status is decided from positions
at the start of each step. `scripts/plate_guide.py` derives the warm-start guide from the solver's optimal
joint plan (works on any solvable plate level; no hand-scripting).

| variant | seeded flaw | solvable | optimal | softlock states | Psyche solo |
|---|---|---|---|---|---|
| plates_clean | none | yes | 14 | 0 | no |
| plates_bypass | wall gap beside the door | yes | 8 | 0 | **yes** |
| plates_unsolvable | 2nd plate missing | **no** | - | - | no |
| plates_softlock | one-way pocket beside Eros | yes | 14 | **116** | no |

```
python -m solver.plate_solver
python -m scripts.make_gif plates_clean
python -m train.ppo_independent --level plates_clean --seed 0 --steps 1200000 --warmstart-frac 0.4
python -m train.ppo_independent --level plates_clean --seed 0 --steps 600000 --psyche-alone
```

## Level 3: The Underworld Box
`envs/box_rules.py` (shared physics) + `solver/box_solver.py` (exact labels) + `scripts/box_guide.py`.
The door seals behind the first crosser unless the lever was pulled earlier (a lever pulled in the same step
does not count); the doorway holds one agent at a time. Psyche cannot see the lever state, so she needs Eros.
Opening the box ends the episode with a one-time reward. Signals: 0-3 move, 4 hold, 5 interact.

| variant | flaw | solvable | optimal | box optimal? |
|---|---|---|---|---|
| box_clean | none (traps exist by design: cross before pulling) | yes | 13 | no (3.8 vs 8.8) |
| box_nolever | no lever: guaranteed softlock | **no** | - | yes (only positive outcome) |
| box_exploit | box reward 30 | yes | 13 | **yes (28.5 vs 8.8)** |

```
python -m solver.box_solver
python -m train.ppo_independent --level box_clean --seed 0 --steps 1200000 --warmstart-frac 0.4
python -m eval.detect_box_flaws --seeds 0 1 2
```

## Human-pair study
Two people play the same environments as the agents, each on their own screen (Psyche blind, Eros sees all,
lamp signals only). Standard library only; no extra installs.
```
python -m human_study.server --pair-id P01          # prints a Psyche URL and an Eros URL
python -m human_study.analyze_logs                  # human vs agent table (practice episodes excluded)
```
Protocol, read-aloud script and caveats: `human_study/PROTOCOL.md`. Logs: `human_study/logs/` (git-ignored).

## Showcase GIFs
```
python -m scripts.make_case_gifs                  # cooperating, softlock, exploit, solo -> results/gifs/
python -m scripts.make_case_gifs --scripted       # preview cooperating + softlock without checkpoints
```
Needs `results/dark_palace_clean`, `plates_softlock`, `box_exploit` and `dark_palace_solo__alone` (seed 0 by default).
