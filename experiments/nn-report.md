# Neural Network Report — Snake Game Outcomes

Generated: 2026-12-29

This is the part I cared about most, and also the part I'm most wary of talking myself into. A small network, 675 parameters, trained only to imitate a teacher — and I wanted to know whether imitation at this size produces something that genuinely plays Snake well, or just something that looks good on the metrics I chose to watch. The honest answer, I think, is somewhere in between, and the tables below are my attempt to show the in-between rather than the flattering version.

## How the network came to be

The model is a plain MLP: 17 inputs, 32 hidden units with ReLU, 3 outputs, all float32, for 675 parameters and 2,700 bytes of raw weights. I deliberately didn't reach for anything fancier. The question this project is asking is about size, so starting with an architecture I completely understood felt more useful than starting with one that might perform better for reasons I couldn't explain.

The 17 inputs are hand-made features, and I'll admit I'm still not fully settled on whether that was the right call. They describe where the food is relative to the heading (ahead, behind, left, right, as booleans, plus forward and sideways distances), the snake's length as a fraction of the board, how far along the Hamiltonian cycle the apple and the tail are from the head, the head's own x and y, and then, for each of the three possible actions, whether that move is immediately dangerous and how far it advances along the cycle. That's the whole view of the world the network gets. It never sees the board. Whether these features are helping it be small, or just helping it be this particular kind of small, is a distinction I keep coming back to and haven't resolved.

What it outputs is simpler: a relative action — straight, right, or left — which gets mapped to an absolute direction. Because the engine forbids reversals, all three are always legal inputs, so the network never spends capacity learning to avoid illegal moves, and I never had to build masking around it. I liked that. One less problem that isn't really the problem.

Training was supervised imitation of a teacher that follows a Hamiltonian cycle with safe shortcuts. The teacher played seeds 1000–1099 and I recorded 800,000 frames of (features, teacher's action); validation used seeds 1100–1119, held out from the start. Fitting used Adam at a learning rate of 0.003, batches of 1024, 100 epochs per fit, seed 42, on CUDA. If I'd stopped there, I'm fairly sure the network would have looked fine on validation and then fallen apart in real games, for a reason I could feel before I measured it: imitation only shows the student positions the teacher visits, and the teacher visits clean ones. The student's own mistakes take it somewhere off that path, and from there it has no idea what to do.

So I did two rounds of DAgger — let the student's current policy play, label the positions it actually reached with the teacher's choice, and add those frames to the training set. That added 3,773,986 frames, for 4,573,986 in total. The agreement between student and teacher on DAgger's own play was 98.90% before the first retrain and 99.48% before the second, which I took as a good sign that the student's distribution and the teacher's were converging. Best validation agreement overall was 99.69%. I want to be careful with that number, though. Agreement measures matching the teacher in positions that arise, and I think it's possible to agree 99.69% of the time and still die in the remaining 0.31% — dying only takes one wrong turn.

For evaluation I used 200 shared seeds, 0–199, the same seeds as the [rules-engine-survey.md](rules-engine-survey.md), with a 20,000-tick cap. The baseline rows (random, greedy, pathfinder) are taken from that survey's raw data rather than re-run, and the teacher was re-run on these exact seeds so its row is paired with the network's. The network itself was evaluated through NumPy forward logic — no PyTorch at inference time — running on the Python port of the Rust engine, whose parity with the Rust original I'd verified on seeds 0–19 for greedy and pathfinder. I cared about that parity check more than its size suggests. If the Python engine disagreed with the Rust one in some corner, I'd have been evaluating the network against a slightly different game than the baselines played, and the comparison would have been quietly meaningless.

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

## 6. What I make of this

The headline, such as it is, is that the network works. It clears a score of 50 in 95.0% of the shared-seed games — the target I'd set myself was roughly 90% — and 100 in 91.5%, with a mean of 240.18 against the teacher's 278.74. It's the only agent up here that's above the greedy and pathfinder baselines by a margin that isn't arguable, and since it learned all of that from 17 numbers per position and no explicit rules, I do think that's worth something.

But I've been turning over the shape of the results more than the averages. Look at the median: 276, against the teacher's 278. In a typical game the network is essentially indistinguishable from its teacher. The mean sits at 240 because of the other tail — a standard deviation of 75.76, a minimum score of 2, and 19% of games ending in death (16% by self-collision, 3% by wall). So the honest description isn't "the network scores 240." It's "the network plays like the teacher in most games, and falls apart completely in a minority of them." Those are different claims, and I think the second one is the true one. It also points at where the remaining problem lives: mostly late-game, when the board is crowded, a shortcut that was safe at length 40 stops being safe at length 200, and one misjudged turn ends it. The tick cap ends most games before the board is cleared, which is why Won is 0% across every agent including the teacher — the teacher isn't failing to win so much as running out of allowed time while winning slowly.

I also notice, comparing across sections, that agreement and survival really are different questions. 99.69% validation agreement coexists with a 19% death rate, and I don't think that's a contradiction; I think it's the imitation problem showing through the DAgger fix without being fully solved by it. The student has seen its own mistakes now, but seeing them labelled isn't the same as learning to avoid the states that produce them, and in crowded late-game positions the teacher's own choice can be a shortcut with a thin margin — imitating a thin margin faithfully still leaves you with a thin margin.

The teacher remains the ceiling here in a specific sense: 0 deaths, 100% at or above 50, standard deviation under 6. Nothing trained by imitation can exceed that ceiling, and this network hasn't. Whether reinforcement learning could is a question I set aside on purpose at the start — I wanted a trustworthy baseline first — and I'm still not sure it's worth revisiting before the compression work, since a smaller network that plays somewhat worse is the actual subject of this project. The immediate next step is pruning and quantization of these 675 parameters toward the ≤512-byte exported target, re-evaluating on these same 200 seeds after each change. I don't know how gracefully it will degrade. That's rather the point of doing it.

Raw data: [nn_eval_raw.csv](nn_eval_raw.csv). Harness: [evaluate.py](../nn/evaluate.py), [train.py](../nn/train.py).

## Reproduce

```powershell
python nn/train.py
python nn/evaluate.py
```
