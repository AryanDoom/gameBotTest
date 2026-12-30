# gameBotTest

I've been thinking about those tiny binaries that somehow pack surprising complexity into a few hundred bytes. You know the ones — a couple hundred bytes and they're doing something that feels like it shouldn't fit. And I kept wondering how far that can actually be pushed. How small can a neural network get before it stops being able to do the thing it learned to do?

Snake seemed like the right way to ask that question. It's simple enough that I can understand every part of it, but it still needs real decisions — where to go, when to take a shortcut, when not to trap yourself. So instead of hand-programming an agent, I trained a small neural network to play it by watching a much stronger teacher, and now I want to see how much of that network I can take away before it falls apart.

My target, if I'm being honest about it, is a network whose exported weights come to 512 bytes or less. I'm not actually sure that's achievable while still playing well. It might not be. But I don't think I can know that until I try to remove things and watch what happens. Which is basically what this whole project is.

The current network is fairly small already — an MLP that goes 17 inputs to 32 hidden units to 3 outputs, 675 parameters in total. As raw float32 weights that's 2,700 bytes, and the saved PyTorch file is 4,809 bytes, though that includes overhead and isn't the format I'd actually deploy. So there's a real gap between where I am now and where I want to be, and closing that gap — pruning and quantization, re-measuring after every step — is the next thing I want to do.

## Where things stand

The playable game came first. `index.html` is a single 2,508-byte file with no assets or dependencies — canvas, arrow keys and WASD, touch swipes, score, game over, restart with R. It exists partly because I wanted something I could just open in a browser and play, and partly because it gave me a concrete reference for what the rules should feel like before I formalised them anywhere.

The rules engine is the part everything else depends on, so I wrote it down properly in `engine/RULES.md` and implemented it in Rust in `engine/src/lib.rs`. It's a 20x20 board, deterministic from a seed, and the engine itself never decides anything — it just applies rules tick by tick and reports what happened. Fifteen unit tests cover the awkward corners: the tail vacating its cell, not vacating when eating, reversal being rejected, and so on. I ended up trusting this one the most, which is why I ported it to Python rather than re-deriving the game a second time.

The baselines came next, mostly because I didn't want to fool myself later. `engine/src/bin/survey.rs` drives three simple agents — random, greedy, and a BFS pathfinder — through 500 shared seeds each, and the results are in `experiments/rules-engine-survey.md`. Random scores basically nothing, which surprised nobody. Greedy averages around 29. Pathfinder gets to about 69 and then usually traps itself. Those numbers matter to me less as results in themselves and more as a floor: anything I train later has to be judged against them, on the same seeds, or the comparison means nothing.

Then there's the Python side in `nn/`. `snake_env.py` is a port of the Rust engine — same board, same apple-spawning LCG, same collision rules — and I made a point of checking it against the Rust survey data rather than assuming. Running `python nn/snake_env.py 20` replays greedy and pathfinder on the first twenty seeds and confirms the Python port agrees exactly. I'm glad I did that, because a subtle mismatch there would have poisoned every training result downstream without me ever noticing.

The teacher is a Hamiltonian cycle over the board with safe shortcuts taken when they can't lead to death. Honestly, it plays almost perfectly — on the evaluation seeds it averages 278.74 and never dies at all, it just runs out of ticks. It's not clever in any learned sense, it's just a very safe strategy, but that made it a good teacher: I didn't need the student to be creative, I needed it to be consistent.

Training itself is imitation. `nn/train.py` records the teacher playing on seeds 1000-1099, turns each position into 17 features — things like where the food is relative to the heading, how far along the cycle the apple and the tail are, whether each possible turn is immediately dangerous — and trains the network to pick the same relative action the teacher picked. Straight, right, or left. I chose relative actions partly because under the no-reversal rule all three are always legal inputs, so the network never has to learn to avoid an illegal move. That seemed like removing a problem I didn't need.

Imitation on its own had a weakness I could feel even before measuring it. The student mostly sees positions the teacher visits, which are clean positions. Once the student makes its own small mistake, it ends up somewhere neither of them trained on, and from there things tend to unravel. So I added two rounds of DAgger: let the network play, and whenever it's in a position of its own making, ask the teacher what it would have done there, and add those frames to the training set. That brought the total to about 4.57 million frames. On held-out seeds the final network agrees with the teacher 99.69% of the time, which sounds near-perfect, though I've learned to be a bit suspicious of agreement as a metric — matching the teacher in positions the teacher would visit is not quite the same thing as surviving your own mistakes.

The evaluation is in `experiments/nn-report.md`, and I tried to make it honest rather than flattering. 200 shared seeds, 20,000-tick cap, same seeds as the survey, and the teacher re-run on those exact seeds so the comparison is paired. The network averages 240.18 with a median of 276. It reaches a score of 50 or more in 95% of games, and 200 or more in 80%. It dies by hitting itself in 16% of games and the wall in 3%, and I notice those failures are mostly late-game, when the board is crowded and the margin for a misjudged shortcut is thin. The teacher, for contrast, dies never. So the network is close to its teacher but not really close at all, if that makes sense — most of the remaining gap is concentrated in a minority of games where it falls apart completely.

## How the pieces fit together

I think the separation ended up mattering more than I expected. The engine owns the rules and nothing else. Agents only ever see positions and return directions; they call `Game::new`, `set_direction`, and `step` and nothing deeper. That sounds obvious, but it meant I could swap agents in and out — random, greedy, pathfinder, teacher, network — without any of them quietly depending on internals that might change. And it meant the evaluation harness could treat every agent the same way, which is the only reason I trust the comparisons in the reports.

The shared seeds are part of the same instinct. Every experiment reports across many games on identical seed sets, never a single run, because a single game of Snake tells you almost nothing. The two generated reports keep their raw per-game data alongside them (`experiments/survey_raw.csv` and `experiments/nn_eval_raw.csv`) so the tables can always be re-derived rather than taken on faith.

## Running things

```powershell
# The browser game — just open it
start index.html

# Engine tests (15 of them)
cargo test --manifest-path engine/Cargo.toml

# Python <-> Rust parity check
python nn/snake_env.py 20

# Train the network (torch + numpy; CUDA if available, CPU otherwise)
python nn/train.py

# Evaluate on 200 shared seeds -> experiments/nn-report.md
python nn/evaluate.py

# Regenerate the baseline survey report
node experiments/analyze.mjs
```

You'll need Python 3.12 with torch and numpy for the `nn/` side, Rust for the engine, and Node only if you want to regenerate the survey report. Training caches its dataset to `nn/dataset_v3.npz`, which is gitignored — 73 MB of frames is not something I want in the repo, and `train.py` regenerates it if it's missing.

## What I still don't know

The obvious next step is pruning and quantization: take the 675-parameter network and remove weights, then precision, re-evaluating on the same 200 seeds after each change to see where it actually breaks. I genuinely don't know where that point is. It might degrade gracefully down to a few hundred bytes, or it might fall off a cliff fairly early, and either answer would tell me something I want to know. The same goes for the export format after that — probably a flat binary of quantized weights with a tiny forward pass, first in NumPy and eventually in Rust or C with no PyTorch anywhere near it. And at some point I want the exported model running inside `index.html`, because being able to watch the size shrink while the snake gets worse (or doesn't) feels like the right way to see this.

There are a couple of choices I made that I keep turning over. Imitation was the faster path to a working agent, and I don't regret it, but it does put a ceiling on the student — it can only ever be as good as the teacher, and in practice it's a bit worse. Reinforcement learning might exceed the teacher eventually, but it also might take far longer to get anywhere trustworthy, and I wanted a baseline I believed in first. The 17 features are another compromise I'm still unsure about. A raw grid would be more general, but it would also make the smallest possible network much larger, which rather defeats the point of the experiment. Whether these features are helping the network be small or just helping it be this particular small are, I think, different questions, and I haven't fully separated them yet.

## Repository layout

```
index.html                  The playable game. One file, no assets.
engine/                     Rust rules engine
  src/lib.rs                The engine itself, plus its tests
  src/bin/survey.rs         Baseline survey harness
  RULES.md                  The written-down rules the engine implements
nn/                         Python training side
  snake_env.py              Python port of the engine (+ parity self-check)
  cycle.py                  Hamiltonian cycle over the 20x20 board
  hamiltonian.py            The teacher: cycle following with safe shortcuts
  features.py               The 17 features, and relative-action helpers
  model.py                  The network definition: 17 -> 32 (ReLU) -> 3
  train.py                  Imitation + DAgger; writes model.pt and model_meta.json
  evaluate.py               200-seed evaluation; regenerates experiments/nn-report.md
  model.pt / model_meta.json  Trained weights and how they were trained
experiments/                Recorded results, each generated by its harness
  rules-engine-survey.md / survey_raw.csv / survey_bench.log
  nn-report.md / nn_eval_raw.csv
  analyze.mjs               Survey CSV + bench log -> survey report
```

## Principles I kept coming back to

Keep the rules, the agents, the training, and the evaluation separate, and let agents touch the engine only through its public API. Use fixed seeds everywhere and identical seed sets for every comparison, because a comparison that isn't paired isn't really a comparison. Measure the actual exported size in bytes rather than counting neurons, since fewer neurons doesn't always mean fewer bytes. Implement the pruning and quantization myself rather than hiding them inside a library — partly for control, partly because I want to understand where the bytes go. And keep the model size conceptually separate from whatever binary eventually runs it. None of this is profound, but every time I was tempted to cut one of these corners, I could feel the results getting harder to trust.
