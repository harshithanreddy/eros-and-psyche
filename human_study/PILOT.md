# Pilot run (author + friend, pair id TEST) -- NOT part of the study data

Run with `--example-code` (players knew the agents' lamp code), practice rounds included in the table.
The log mixed two sessions under one id (9 + 12 = 21 episodes; inferred, logs had no timestamps yet).

| level | n | human success | human median steps | agent success | agent steps |
|---|---|---|---|---|---|
| dark_palace_clean | 8 | 0.88 (7 success, 1 pit) | 13 | 0.79 | 11 |
| plates_clean | 8 | 1.00 | 18 | 1.00 | 14 |
| box_clean | 5 | 0.40 (2 success, 2 box, 1 timeout) | 17.5 | 1.00 | 13 |

## What it showed
1. With a code to follow, humans were about as successful as the agents on L1/L2 but slower (L2: 18 vs 14 steps).
2. The one-step lamp lag was the main confusion (players' report). It is intentional (the agents have it too).
3. L3 was hardest because the protocol never said what the box does: two rounds ended by opening it. A curious
   human grabs the one interactive object. Whether to tell players is now an explicit choice (`--box-warning`).
4. Players initially could not tell the lamp was working; the UI was reworked (lamp border, "what Psyche sees",
   history strip).

## Consequences for the real study
- Unique pair id per pair; the server now refuses to append to an existing log (`--append` overrides).
- Logs now record timestamp, session id, example-code and box-warning flags; the analysis lists sessions and warns if mixed.
- Real pairs get NO `--example-code` (they must invent a code), so this pilot pair cannot be one of them.
- Choose the box rule once and keep it for all pairs: tell them (coordination test) or don't (temptation test).

## Caveats
One pair, who built the study; example code shown; mixed sessions; practice rounds included; n = 5-8 per level.
Descriptive only.
