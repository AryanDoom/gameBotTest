# NeuroShrink

An experimental project investigating **how small a neural network can become while still performing a learned task**, using Snake as the testbed.

The inspiration is tiny binaries that pack surprising complexity into a few hundred bytes. Instead of hand-programming an agent, we train a neural network to play Snake, then progressively remove neurons, connections, and precision to find out how much of the network is actually necessary.

**Experimental target:** a reasonably capable Snake-playing network whose exported model representation is **512 bytes or less**. This is a goal to investigate, not a guaranteed outcome.


## Core principles

- Keep the game environment independent of the neural network and agents.
- Keep training, evaluation, and compression separate.
- Reproducible experiments via fixed random seeds and shared evaluation seeds.
- Never judge a model on a single game run; always evaluate across many seeds.
- Implement pruning and quantization directly rather than hiding them behind libraries.
- Measure the **actual exported model size in bytes**, not just neuron count (fewer neurons does not always mean fewer bytes).
- Keep model storage size distinct from the size of the complete inference executable.
- Avoid unnecessary abstractions and infrastructure.

## Proposed repository structure

```
.
├── README.md
├── snake/
│   ├── environment.py      # Grid-based Snake simulation, deterministic seeding
│   └── state.py            # State representation / observation helpers
├── agents/
│   ├── random_agent.py     # Valid-action baseline
│   ├── rule_agent.py       # Handcrafted heuristic baseline
│   └── nn_agent.py         # Neural-network policy (no hardcoded decisions)
├── training/
│   └── train.py            # Training loop (RL or supervised from rule agent)
├── evaluation/
│   └── evaluate.py         # Multi-seed benchmarking, shared metrics
├── compression/
│   ├── pruning.py          # Magnitude, neuron, structured, iterative pruning
│   ├── quantization.py     # Reduced-precision / low-bit weights
│   └── export.py           # Compact binary weight serialization
├── inference/
│   └── (future)            # Minimal C or Rust forward pass, no PyTorch
├── experiments/
│   └── (results, configs)  # Recorded configurations and measured metrics
├── frontend/
│   └── (future)            # HTML/CSS/vanilla JS/Canvas visualisation
└── requirements.txt
```

## Components and how they interact

- **Snake environment** (`snake/`): owns game rules, board state, food spawning, collisions, scoring, and seeded RNG. Exposes reset(seed), get_state(), step(action), is_done(), and score/metrics. Agents only read observations and return actions; they never mutate the environment.
- **Agents** (`agents/`): consume observations from the environment and produce actions. The random and rule-based agents establish baselines; the neural agent maps numerical observations to an action with no manually coded game logic.
- **Training** (`training/`): updates neural agent parameters using the environment, without implementing game rules itself.
- **Evaluation** (`evaluation/`): runs any agent against the same set of seeds and reports comparable metrics.
- **Compression** (`compression/`): takes a trained model and produces smaller variants (pruned, quantized, exported), feeding each back into evaluation.
- **Export & inference**: serialize weights into a compact binary format and, later, run a minimal custom forward pass in C or Rust with no PyTorch dependency.
- **Frontend** (future): displays the game, agent decisions, network architecture, and pruning process from recorded data.

## Staged development plan

### Stage 1 — Project setup and Snake environment
- Set up Python environment with PyTorch, NumPy, Matplotlib and a `requirements.txt`.
- Implement a 15x15 seeded headless Snake simulation with a clean agent-facing interface.
- **Completion criteria:** deterministic replay for a given seed; food never spawns on occupied cells; wall and self-collision terminate the game; food increases length and score; basic tests pass.

### Stage 2 — Random and rule-based agents
- Implement a random valid-action baseline and a handcrafted heuristic agent that seeks food while avoiding collisions.
- Document the rule-based agent's limitations.
- **Completion criteria:** both agents run through the environment interface without touching internals; rule agent clearly outperforms random on a fixed seed set; limitations documented.

### Stage 3 — Evaluation and benchmarking
- Build a shared multi-seed evaluation harness and define the standard metric set.
- **Completion criteria:** every experiment reports neurons, connections, parameters, model size in bytes, average score, average survival time, success rate across seeds, and inference time where practical; identical seeds used for all comparisons.

### Stage 4 — Neural network implementation and training
- Start with a small, understandable architecture; scale up to larger configurations (e.g. 256 neurons) only once the pipeline works.
- Train the network to play Snake with no hardcoded game decisions.
- **Completion criteria:** trained network plays via the same agent interface, beats the random baseline on the shared evaluation seeds, and training is reproducible from a fixed seed.

### Stage 5 — Pruning experiments
- Implement magnitude-based weight pruning, neuron ablation, structured pruning, and iterative pruning with retraining from scratch.
- Compare pruned models against independently trained small architectures.
- **Completion criteria:** each pruning method produces measurable variants evaluated with the standard metrics; pruned vs. scratch-trained comparisons recorded for equivalent sizes.

### Stage 6 — Quantization and model export
- Experiment with reduced-precision and low-bit/binary weights.
- Implement a compact binary export format and measure real byte size.
- **Completion criteria:** exported files can be reloaded and reproduce predictions; byte size is measured and reported separately for each variant; accuracy/size trade-off documented.

### Stage 7 — Visualisation
- Build an HTML/CSS/vanilla JS Canvas frontend showing the game, agent decisions, network architecture, and the pruning process.
- **Completion criteria:** frontend renders recorded games and network states without extra dependencies; displays the effect of compression on performance.

### Stage 8 — Custom minimal inference engine
- Implement forward propagation in C or Rust that loads the exported weights with no PyTorch dependency.
- **Completion criteria:** engine reproduces exported model decisions on evaluation seeds; inference executable size reported separately from model size.

Later stages can be reordered as results inform priorities.

## Technology stack

- **Backend / ML:** Python, PyTorch, NumPy, Matplotlib
- **Game simulation:** Python, headless for fast training and evaluation
- **Frontend:** HTML, CSS, vanilla JavaScript, Canvas API
- **Future inference engine:** C or Rust, custom forward propagation

No FastAPI, WebSockets, databases, Docker, or other infrastructure unless a concrete requirement appears.

## Open decisions and technical uncertainties

To be resolved before implementation begins:

1. **Training method:** reinforcement learning (e.g. DQN / policy gradient) vs. supervised imitation of the rule-based agent. Imitation is simpler and faster to bootstrap; RL can exceed the teacher. Which first?
2. **Observation representation:** local danger/food-direction features vs. full 15x15 grid (plus directional channels). Affects input size and minimum feasible model.
3. **Action space:** absolute directions (up/down/left/right) with invalid-move masking vs. relative turns (straight/left/right).
4. **Rule-based agent design:** safety-first pathfinding (e.g. BFS to food with a survival fallback) vs. simple greedy heuristics, and how to handle the "chasing own tail" trap.
5. **Pruning order:** which techniques to try first and how much retraining budget to allow per pruning step.
6. **Weight representation for <512 bytes:** quantized int8/int4, binary weights, or a compact custom encoding, and whether the format must survive future architecture changes.
7. **Evaluation protocol:** number of seeds, max ticks per episode, and the definition of "success rate" (score threshold, survival threshold, or both).
8. **Export format:** fixed header + flat weight array vs. a more structured encoding, balancing simplicity, size, and extensibility.
9. **Frontend data source:** live simulation in-browser vs. replaying recorded traces exported from Python.
10. **Fitness target:** what counts as "reasonably capable" Snake performance for the 512-byte goal.
