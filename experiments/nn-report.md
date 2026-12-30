# Neural Network Report — Snake Game Outcomes

Generated: 2026-12-29

## Method

- Model: MLP **17 -> 32 (ReLU) -> 3**, float32, **675 parameters** (2700 bytes raw weights).
- Input features (17): food ahead/behind/right/left booleans, relative food forward/right distance, length/400, apple and tail cycle distance, head x/y, and per-action (straight/right/left) danger + cycle delta.
- Output: relative action (straight / right / left), mapped to an absolute direction; the engine's no-reversal rule guarantees all three are legal inputs.
- Training: supervised imitation of the **hamiltonian-cycle + safe shortcuts** teacher on seeds 1000-1099 (800000 frames), validation on seeds 1100-1119.
- DAgger: 2 round(s) of teacher-labelled frames from the network's own play (3773986 extra frames, 4573986 total).
- Training settings: Adam lr=0.003, batch 1024, 100 epochs per fit, seed 42, CUDA. Best validation teacher agreement: 99.69%.
- Evaluation: **200 shared seeds (0-199)**, the same seeds as [rules-engine-survey.md](rules-engine-survey.md), tick cap **20,000**; baseline rows (random, greedy, pathfinder) are taken from that survey's raw data. The **teacher** row is the Hamiltonian-cycle teacher re-run on the same seeds.
- The network is evaluated through NumPy forward logic (no PyTorch at inference time) on the Python port of the Rust rules engine (parity verified on seeds 0-19 for greedy and pathfinder).
- Raw data: [nn_eval_raw.csv](nn_eval_raw.csv). Harness: [evaluate.py](../nn/evaluate.py), [train.py](../nn/train.py).

## 1. Overall performance

| Agent | Games | Mean score | Median score | Std dev | Min | p90 | p99 | Max | Mean ticks | Median ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 200 | 0.12 | 0.0 | 0.36 | 0 | 1.0 | 1.0 | 2 | 70.4 | 57.5 |
| greedy | 200 | 29.16 | 29.0 | 9.39 | 8 | 40.1 | 51.0 | 55 | 418.8 | 410.5 |
| pathfinder | 200 | 69.67 | 71.5 | 20.38 | 12 | 96.1 | 110.0 | 115 | 1137.4 | 1117.5 |
| teacher | 200 | 278.74 | 278.0 | 5.96 | 262 | 286.0 | 292.0 | 294 | 20000.0 | 20000.0 |
| nn | 200 | 240.18 | 276.0 | 75.76 | 2 | 284.0 | 291.0 | 295 | 17354.9 | 20000.0 |

## 2. Game outcomes

| Agent | Hit wall | Hit self | Won (board cleared) | Timeout (20k ticks) |
|---|---:|---:|---:|---:|
| random | 200 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| greedy | 0 (0.0%) | 200 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| pathfinder | 20 (10.0%) | 180 (90.0%) | 0 (0.0%) | 0 (0.0%) |
| teacher | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 200 (100.0%) |
| nn | 6 (3.0%) | 32 (16.0%) | 0 (0.0%) | 162 (81.0%) |

## 3. Success rates (share of games reaching a score threshold)

| Agent | Score ≥ 1 | Score ≥ 10 | Score ≥ 25 | Score ≥ 50 | Score ≥ 100 | Score ≥ 200 |
|---|---:|---:|---:|---:|---:|---:|
| random | 11.5% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| greedy | 100.0% | 99.0% | 71.5% | 2.0% | 0.0% | 0.0% |
| pathfinder | 100.0% | 100.0% | 99.0% | 82.0% | 5.5% | 0.0% |
| teacher | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| nn | 100.0% | 98.5% | 96.5% | 95.0% | 91.5% | 80.0% |

## 4. Score distribution (share of games by score band)

| Agent | 0 | 1–4 | 5–9 | 10–19 | 20–49 | 50–99 | 100–199 | 200–397 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 88.5% | 11.5% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| greedy | 0.0% | 0.0% | 1.0% | 16.0% | 81.0% | 2.0% | 0.0% | 0.0% |
| pathfinder | 0.0% | 0.0% | 0.0% | 1.0% | 17.0% | 76.5% | 5.5% | 0.0% |
| teacher | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| nn | 0.0% | 1.0% | 0.5% | 1.5% | 2.0% | 3.5% | 11.5% | 80.0% |

## 5. Throughput

- Neural network: 200 games, 3,470,982 rule steps in 129.5 s → **26,798 steps/sec** (NumPy inference + Python env).
- Teacher: 200 games, 4,000,000 rule steps in 62.4 s → **64,108 steps/sec**.
- Saved PyTorch file size: 4809 bytes (includes state-dict overhead; not the deployed format).

## 6. Notes

- The NN clears score ≥50 in **95.0%** of shared-seed games (target: ~90%) and ≥100 in **91.5%**; mean score 240.18 vs teacher 278.74.
- Remaining NN failures are mostly late-game self-collisions and wall hits; the tick cap (20,000) ends most games before the board is cleared, so Won is rare for every agent.
- The neural network is the only agent above the greedy/pathfinder baselines; the Hamiltonian teacher remains the ceiling (0 deaths, 100% ≥ 50).
- Next step: pruning and quantization of the 675-parameter network toward the ≤512-byte exported-model target.

## Reproduce

```powershell
python nn/train.py
python nn/evaluate.py
```
