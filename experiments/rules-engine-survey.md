# Rules Engine Survey — Snake Game Outcomes

Generated: 2026-12-29

I wanted a floor before I wanted anything else. It seemed too easy to train a network, watch it score 200-something, and feel good about it, without ever establishing what a dumb agent or a simple hand-written one would have done on the same games. So this survey exists mainly to be unflattering reference data: three baseline agents, driven through the Rust engine, on 500 shared seeds each. Everything I train later gets compared against these numbers, on seeds drawn from the same pool, or the comparison is worth very little.

## How it was run

The engine is the Rust one in `engine/src/lib.rs` — 20x20 board, snake starting at length 3 with its head at (10,10) heading right. The harness is `engine/src/bin/survey.rs`, and I'm reasonably attached to one detail about it: it drives the engine only through its public API — `Game::new`, `set_direction`, `step` — the same way an agent would. The engine never decides moves, and nothing in the survey reaches inside it. That separation is the whole reason I trust these results to mean what they say.

Every agent played the same 500 seeds, 0 through 499, which is what makes the comparison paired rather than merely adjacent. Each game was capped at 20,000 ticks; a game that reached the cap without ending is reported as a Timeout. In practice none of these three agents ever came close to that cap, which tells you something about them already.

The agents themselves are deliberately unimpressive, and I wrote them to be different kinds of unimpressive. Random picks uniformly among the legal non-reversing directions — it's the control group, the answer to "what if the agent knew nothing at all." Greedy picks, among safe moves, the one that minimises Manhattan distance to the apple; ties are broken with a seeded random choice so runs stay reproducible. Pathfinder is the first one I'd defend as a real strategy: breadth-first search to the apple through free cells, falling back to whichever safe move leaves the largest reachable free area (a flood fill). It also breaks ties randomly, with its own seed.

Raw per-game data is in [survey_raw.csv](survey_raw.csv), and the harness is [survey.rs](../engine/src/bin/survey.rs). I kept the raw data rather than just the tables because tables are easy to generate and hard to audit, and I'd rather be able to re-derive every number here.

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

| Agent | Score ≥ 1 | Score ≥ 10 | Score ≥ 25 | Score ≥ 50 | Score ≥ 100 | Score ≥ 200 |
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

## 6. What I make of this

Random is there mostly to be embarrassed, and it obliges: a mean score of 0.10, dead by wall in every single game within about 70 ticks. I don't think that tells me anything I didn't already believe, but establishing it formally did matter to me. "Better than random" is a claim people make loosely; now I have the actual number to make it against.

Greedy is more interesting to me than its score suggests. It averages 29.14, and it never — not once, in 500 games — hits a wall. It always dies by hitting itself. I think that's the strategy showing through honestly: greedy avoids immediate death, beelines for the apple by Manhattan distance, and has no concept of the trap it's walking into until the "safe move" set is empty or nearly so. It reaches 50 in only 1.0% of games, and the distribution is tight — most games land between 20 and 49. It is, in other words, reliably mediocre, which is not nothing. A reliably mediocre floor is more useful than a dramatic one.

Pathfinder roughly doubles it, 68.78 on average, and gets past 50 in 81.2% of games. But I notice it still dies by self-collision 89.6% of the time, and I don't think that's a bug so much as the absence of a long-term plan. BFS finds a route to the apple; the flood-fill fallback avoids obviously sealed-off pockets. Neither of those is the same as thinking about where you'll be after eating, with a longer body, in a board you just made more crowded. Its scores spread wider, too — a standard deviation near 20, a max of 117 — which feels right for a strategy that's good locally and blind globally.

Throughput-wise, the engine simulated 808,515 steps in 15.05 seconds in a release build, about 53,735 steps per second, averaging 539 ticks per game across the agents. I'm not claiming that's fast in any absolute sense — the Python version later turned out slower per step but still fast enough for training — but it was fast enough that a 500-seed survey felt like something I could rerun casually rather than an event. That matters more than the raw number, I think. An evaluation you can rerun is an evaluation you'll actually rerun.

A few notes I want recorded alongside the numbers. The rules engine itself never decides moves; every game above was driven externally by a baseline agent, which is the design working as intended. All 15 unit tests in the engine pass (`cargo test`), and this survey is effectively those rules exercised at length — thousands of ticks of collisions, growth, and tail-chasing that no hand-written test list would cover. And same seed means same apple sequence and same game result, because the spawning uses a deterministic LCG. That determinism is what makes the paired-seed comparison possible at all, and what later lets the Python port be checked against this data exactly.

## Reproduce

```powershell
cd engine
cargo run --release --bin survey -- 500 > ..\experiments\survey_raw.csv
node ..\experiments\analyze.mjs
```
