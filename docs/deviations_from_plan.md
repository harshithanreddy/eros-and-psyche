# Deviations from the project plan (state these in the write-up)

| # | plan | what was built | why |
|---|---|---|---|
| 1 | Level 1 pit layout fixed | pits resampled every episode | with fixed pits a blind Psyche memorises the safe path and stops needing Eros |
| 2 | signals have no pre-assigned meaning | warm start: scripted/solver guide teaches a signalling convention, Eros imitates, then PPO | independent PPO and MAPPO both failed to learn signalling (~24%, signals ignored) |
| 3 | SB3 + SuperSuit | custom CleanRL-style independent PPO | agents have different observation/action spaces; parameter-sharing wrappers need identical ones |
| 4 | reward: sparse + step penalty + pit/timeout penalty | + potential-based shaping (L1 shared; L2 Psyche only); timeout = pit penalty | random play almost never succeeds; timeout cheaper than pit made agents freeze |
| 5 | Level 2: two doors, plate + lever, crates, narrow gap (capability asymmetry) | plates-only relay through ONE door, two plates, no lever/crates/gap | simplification chosen by default; flaws mapped: crate-solo -> bypass gap, crate-blocks-gap -> one-way pocket softlock, plus an unsolvable variant |
| 6 | solo test: no-op one agent in the pair, plus single-agent training | Psyche-alone training only (Eros-alone not trained; solver labels both) | warm-started pair is contaminated by the guide |
| 7 | softlock: log final states of failed episodes | recovery test from random-walk states, compared with solver | agents trained along the guide path rarely reach traps on their own |
| 8 | 5 seeds per environment | 3 (L1), 2 (L2) so far | time; the final runs should use 5 |
| 9 | Eros observes own + Psyche position | also observes his own last signal | the guide needs it to predict where Psyche will be |
