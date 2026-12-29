# Rules Engine Survey — Snake Game Outcomes

Generated: 2026-12-29

## Method

- Engine: Rust rules engine (`engine/src/lib.rs`), board **20×20** (400 cells), initial length 3, start head (10,10) heading Right.
- Harness: `engine/src/bin/survey.rs`, drives the engine only through its public API (`Game::new`, `set_direction`, `step`).
- Seeds: **500 shared seeds (0–499)** per agent — the same 500 seeds for every agent, so comparisons are paired.
- Tick cap: **20,000** ticks per game (ended games are reported as Timeout).
- Agents (baseline players, not part of the rules engine):
  - **random** — uniform over legal non-reversing directions.
  - **greedy** — picks the safe move minimizing Manhattan distance to the apple; seeded random tie-break.
  - **pathfinder** — BFS to the apple through free cells; falls back to maximizing reachable free area (flood fill). Seeded random tie-break.
- Raw data: [survey_raw.csv](survey_raw.csv). Harness: [survey.rs](../engine/src/bin/survey.rs).

## 1. Overall performance

| Agent | Games | Mean score | Median score | Std dev | Min | p90 | p99 | Max | Mean ticks | Median ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 500 | 0.10 | 0.0 | 0.32 | 0 | 0.0 | 1.0 | 2 | 70.0 | 56.0 |
| greedy | 500 | 29.14 | 29.0 | 9.02 | 6 | 41.0 | 49.0 | 55 | 421.2 | 417.0 |
| pathfinder | 500 | 68.78 | 70.0 | 19.72 | 12 | 95.0 | 110.0 | 117 | 1125.8 | 1104.0 |

## 2. Game outcomes

| Agent | Hit wall | Hit self | Won (board cleared) | Timeout (20k ticks) |
|---|---:|---:|---:|---:|
| random | 500 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| greedy | 0 (0.0%) | 500 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| pathfinder | 52 (10.4%) | 448 (89.6%) | 0 (0.0%) | 0 (0.0%) |

## 3. Success rates (share of games reaching a score threshold)

| Agent | Score ≥ 1 | ≥ 10 | ≥ 25 | ≥ 50 | ≥ 100 | ≥ 200 |
|---|---:|---:|---:|---:|---:|---:|
| random | 9.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| greedy | 100.0% | 99.0% | 69.2% | 1.0% | 0.0% | 0.0% |
| pathfinder | 100.0% | 100.0% | 99.4% | 81.2% | 5.2% | 0.0% |

## 4. Score distribution (share of games by score band)

| Agent | 0 | 1–4 | 5–9 | 10–19 | 20–49 | 50–99 | 100–199 | 200–397 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 90.2% | 9.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| greedy | 0.0% | 0.0% | 1.0% | 14.4% | 83.6% | 1.0% | 0.0% | 0.0% |
| pathfinder | 0.0% | 0.0% | 0.0% | 0.4% | 18.4% | 76.0% | 5.2% | 0.0% |

## 5. Engine throughput

- Total rule steps simulated: **808,515**
- Elapsed: **15.05 s** (release build)
- Throughput: **53,735 steps/sec**
- Mean ticks per game across all agents: **539.0**

## 6. Notes

- The rules engine itself never decides moves; every game above is driven externally by a baseline agent.
- All 15 unit tests in the engine (`cargo test`) pass; the survey exercises those rules in long play.
- Same seed → same apple sequence and same game result (deterministic LCG).

## Reproduce

```powershell
cd engine
cargo run --release --bin survey -- 500 > ..\experiments\survey_raw.csv
node ..\experiments\analyze.mjs
```
