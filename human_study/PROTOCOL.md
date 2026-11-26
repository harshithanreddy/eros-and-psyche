# Human-pair study protocol (3-5 pairs of friends)

**Question:** how do two humans, with the same information split as the agents, compare on the three *clean* levels
(success, solution length, how they use the lamp)?

## Setup (10 min)
1. Start the server on one laptop: `python -m human_study.server --pair-id P01` (new id per pair: P01, P02, ...; the
   server refuses to reuse an id unless you pass `--append`). Do NOT pass `--example-code` for real pairs.
2. One player opens the **Psyche** URL, the other the **Eros** URL (printed in the console), on **separate screens**
   that the other player cannot see (two rooms, or back-to-back laptops). Do not reuse an id.
3. Nobody should look at the other's screen, ever. The server does not enforce this.

## What to tell the players (read aloud)
- "You are a team. One of you is blind, the other sees the whole map. You win a round when both of you stand on a
  green exit tile at the same time."
- "The seeing player has a coloured lamp. The lamp is the *only* way to talk during play. Nothing about the colours
  is agreed in advance."
- "You get a short briefing to talk before the first round (the screen counts down). After that: silence."
- "The lamp reaches the blind player one step late: after you both move, she sees what the seeing player chose."
- Box rule (pick ONE for all pairs and record it): either add `--box-warning` (players are told opening the box ends the
  round) or leave it off (players discover it; the pilot pair opened it in 2 of 5 rounds).
- "The first round of each level is practice and is not scored. There is a step limit per round."
- "You may stop at any time. Only your pair id, moves and an optional comment are saved; no names."

## Design choices to keep fixed across pairs
- Level order: dark_palace_clean, plates_clean, box_clean. For 4+ pairs, counterbalance by reordering with
  `--levels` (e.g. P03/P04: box_clean plates_clean dark_palace_clean) and record the order.
- Same layout seeds for every pair (default `--seed-base 0`), so human and agent pit layouts match.
- Step limit = the agents' limit (60). Do not pass `--max-steps` unless you report it.
- Psyche sees a green glow on an exit tile (agents learn exit positions from reward). Use `--no-exit-glow` to drop it.

## After play (5 min debrief, write down answers)
1. Did you develop a code for the lamp? What were the meanings?
2. When did it first work? What went wrong most?
3. (Psyche) Did you ever feel you were guessing? (Eros) Did you trust Psyche was following you?

## Analysis
`python -m human_study.analyze_logs` -> per-level human success, median steps, lamps used, switches, next to the
agents' numbers from `results/`. Report with 3-5 pairs as *descriptive only* (no significance claims).

## Caveats to state
Humans have memory (the trail) and the exit glow; agents have neither. Humans had a briefing; agents had a guide.
The Level 3 box here is the clean one (small reward), so it tests coordination, not temptation.
Players were friends, not a random sample. 3-5 pairs cannot support statistics.

## Pilot
See `human_study/PILOT.md` (author + friend, with the example code; not study data).
