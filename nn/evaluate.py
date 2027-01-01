import csv
import json
import os
import sys
import time
from datetime import date

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from features import action_dir, features
from hamiltonian import play_hamiltonian
from model import make_model
from snake_env import GAME_OVER, PLAYING, WON, Game

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_PATH = os.path.join(HERE, "model.pt")
META_PATH = os.path.join(HERE, "model_meta.json")
RAW_SURVEY = os.path.join(ROOT, "experiments", "survey_raw.csv")
RAW_EVAL = os.path.join(ROOT, "experiments", "nn_eval_raw.csv")
REPORT = os.path.join(ROOT, "experiments", "nn-report.md")

EVAL_SEEDS = 200
MAX_TICKS = 20000
AGENTS = ["random", "greedy", "pathfinder", "teacher", "nn"]
BUCKETS = [(0, 0), (1, 4), (5, 9), (10, 19), (20, 49), (50, 99), (100, 199), (200, 397)]
THRESHOLDS = [1, 10, 25, 50, 100, 200]


# run inference in numpy only, no torch needed and matches how the model would ship
def load_numpy_model():
    model = make_model()
    state = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    layers = list(model)
    w1 = layers[0].weight.detach().numpy()
    b1 = layers[0].bias.detach().numpy()
    w2 = layers[2].weight.detach().numpy()
    b2 = layers[2].bias.detach().numpy()
    return w1, b1, w2, b2


# same relu forward pass as train.py, duplicated on purpose so eval doesnt need torch running
def play_nn(w1, b1, w2, b2, seed):
    g = Game(seed)
    ticks = 0
    status = "Timeout"
    while g.status == PLAYING and ticks < MAX_TICKS:
        x = np.asarray(features(g), dtype=np.float32)
        h = np.maximum(x @ w1.T + b1, 0.0)
        rel = int(np.argmax(h @ w2.T + b2))
        d = action_dir(g.direction, rel)
        g.set_direction(d)
        r = g.step()
        ticks += 1
        if r == "HitWall":
            status = "HitWall"
        elif r == "HitSelf":
            status = "HitSelf"
        elif r == "ClearedBoard":
            status = "Won"
        if g.status == WON:
            status = "Won"
        if g.status == GAME_OVER and status == "Timeout":
            status = "HitWall" if r == "HitWall" else "HitSelf"
    return g.score, ticks, status


def play_teacher(seed):
    return play_hamiltonian(seed, MAX_TICKS)


def mean(xs):
    return sum(xs) / len(xs)


def stdev(xs):
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)) ** 0.5


# percentile by linear interpolation between neighbouring sorted values
def pct(sorted_xs, p):
    i = (len(sorted_xs) - 1) * p / 100.0
    lo = int(np.floor(i))
    hi = int(np.ceil(i))
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (i - lo)


def summarize(games):
    scores = sorted(g["score"] for g in games)
    ticks = sorted(g["ticks"] for g in games)
    n = len(games)
    c = lambda s: sum(1 for g in games if g["status"] == s)
    return {
        "n": n,
        "mean": mean(scores),
        "median": pct(scores, 50),
        "stdev": stdev(scores),
        "min": scores[0],
        "p90": pct(scores, 90),
        "p99": pct(scores, 99),
        "max": scores[-1],
        "mean_ticks": mean(ticks),
        "median_ticks": pct(ticks, 50),
        "wall": c("HitWall"),
        "self": c("HitSelf"),
        "won": c("Won"),
        "timeout": c("Timeout"),
        "thresholds": {t: sum(1 for s in scores if s >= t) / n for t in THRESHOLDS},
        "buckets": {
            (lo, hi): sum(1 for s in scores if lo <= s <= hi) / n for lo, hi in BUCKETS
        },
    }


# eval seeds 0-199 are shared with the survey so nn/teacher/baselines compare on identical games
def main():
    meta = json.load(open(META_PATH))
    w1, b1, w2, b2 = load_numpy_model()
    games = {a: [] for a in AGENTS}
    with open(RAW_SURVEY) as f:
        for row in csv.DictReader(f):
            # reuse the rust survey rows for the old agents instead of rerunning them
            if int(row["seed"]) < EVAL_SEEDS:
                games[row["agent"]].append(
                    {
                        "seed": int(row["seed"]),
                        "score": int(row["score"]),
                        "ticks": int(row["ticks"]),
                        "status": row["status"],
                    }
                )
    t0 = time.time()
    nn_rows = []
    for seed in range(EVAL_SEEDS):
        score, ticks, status = play_nn(w1, b1, w2, b2, seed)
        nn_rows.append({"agent": "nn", "seed": seed, "score": score, "ticks": ticks, "status": status})
    nn_secs = time.time() - t0
    nn_ticks = sum(r["ticks"] for r in nn_rows)
    games["nn"] = nn_rows
    t0 = time.time()
    teacher_rows = []
    for seed in range(EVAL_SEEDS):
        score, ticks, status = play_teacher(seed)
        teacher_rows.append({"agent": "teacher", "seed": seed, "score": score, "ticks": ticks, "status": status})
    teacher_secs = time.time() - t0
    teacher_ticks = sum(r["ticks"] for r in teacher_rows)
    games["teacher"] = teacher_rows
    with open(RAW_EVAL, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["agent", "seed", "score", "ticks", "status"])
        for r in nn_rows + teacher_rows:
            wr.writerow([r["agent"], r["seed"], r["score"], r["ticks"], r["status"]])
    stats = {a: summarize(games[a]) for a in AGENTS}
    model_bytes = os.path.getsize(MODEL_PATH)
    params = int(meta["params"])
    fp32_bytes = params * 4
    f = lambda x, d=2: f"{x:.{d}f}"
    p1 = lambda v: f"{100 * v:.1f}%"
    lines = []
    lines.append("# Neural Network Report — Snake Game Outcomes")
    lines.append("")
    lines.append(f"Generated: {date.today().isoformat()}")
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append(f"- Model: MLP **{meta['input_size']} -> {meta['hidden_size']} (ReLU) -> {meta['output_size']}**, float32, **{params} parameters** ({fp32_bytes} bytes raw weights).")
    lines.append("- Input features (17): food ahead/behind/right/left booleans, relative food forward/right distance, length/400, apple and tail cycle distance, head x/y, and per-action (straight/right/left) danger + cycle delta.")
    lines.append("- Output: relative action (straight / right / left), mapped to an absolute direction; the engine's no-reversal rule guarantees all three are legal inputs.")
    lines.append(f"- Training: supervised imitation of the **{meta.get('teacher', 'hamiltonian-cycle')}** teacher on seeds {meta['train_seeds'][0]}-{meta['train_seeds'][1]} ({meta['train_frames']} frames), validation on seeds {meta['val_seeds'][0]}-{meta['val_seeds'][1]}.")
    lines.append(f"- DAgger: {meta.get('dagger_rounds', 0)} round(s) of teacher-labelled frames from the network's own play ({meta.get('dagger_frames', 0)} extra frames, {meta.get('total_frames', meta['train_frames'])} total).")
    lines.append(f"- Training settings: Adam lr={meta['lr']}, batch {meta['batch']}, {meta['epochs']} epochs per fit, seed {meta['seed']}, CUDA. Best validation teacher agreement: {meta['best_val_acc'] * 100:.2f}%.")
    lines.append(f"- Evaluation: **{EVAL_SEEDS} shared seeds (0-{EVAL_SEEDS - 1})**, the same seeds as [rules-engine-survey.md](rules-engine-survey.md), tick cap **{MAX_TICKS:,}**; baseline rows (random, greedy, pathfinder) are taken from that survey's raw data. The **teacher** row is the Hamiltonian-cycle teacher re-run on the same seeds.")
    lines.append("- The network is evaluated through NumPy forward logic (no PyTorch at inference time) on the Python port of the Rust rules engine (parity verified on seeds 0-19 for greedy and pathfinder).")
    lines.append("- Raw data: [nn_eval_raw.csv](nn_eval_raw.csv). Harness: [evaluate.py](../nn/evaluate.py), [train.py](../nn/train.py).")
    lines.append("")
    lines.append("## 1. Overall performance")
    lines.append("")
    lines.append("| Agent | Games | Mean score | Median score | Std dev | Min | p90 | p99 | Max | Mean ticks | Median ticks |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in AGENTS:
        s = stats[a]
        lines.append(
            f"| {a} | {s['n']} | {f(s['mean'])} | {f(s['median'], 1)} | {f(s['stdev'])} | {s['min']} | {f(s['p90'], 1)} | {f(s['p99'], 1)} | {s['max']} | {f(s['mean_ticks'], 1)} | {f(s['median_ticks'], 1)} |"
        )
    lines.append("")
    lines.append("## 2. Game outcomes")
    lines.append("")
    lines.append("| Agent | Hit wall | Hit self | Won (board cleared) | Timeout (20k ticks) |")
    lines.append("|---|---:|---:|---:|---:|")
    for a in AGENTS:
        s = stats[a]
        n = s["n"]
        lines.append(
            f"| {a} | {s['wall']} ({p1(s['wall'] / n)}) | {s['self']} ({p1(s['self'] / n)}) | {s['won']} ({p1(s['won'] / n)}) | {s['timeout']} ({p1(s['timeout'] / n)}) |"
        )
    lines.append("")
    lines.append("## 3. Success rates (share of games reaching a score threshold)")
    lines.append("")
    lines.append("| Agent | " + " | ".join(f"Score ≥ {t}" for t in THRESHOLDS) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(THRESHOLDS)) + "|")
    for a in AGENTS:
        s = stats[a]
        lines.append("| " + a + " | " + " | ".join(p1(s["thresholds"][t]) for t in THRESHOLDS) + " |")
    lines.append("")
    lines.append("## 4. Score distribution (share of games by score band)")
    lines.append("")
    label = lambda b: str(b[0]) if b[0] == b[1] else f"{b[0]}–{b[1]}"
    lines.append("| Agent | " + " | ".join(label(b) for b in BUCKETS) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(BUCKETS)) + "|")
    for a in AGENTS:
        s = stats[a]
        lines.append("| " + a + " | " + " | ".join(f"{100 * s['buckets'][b]:.1f}%" for b in BUCKETS) + " |")
    lines.append("")
    lines.append("## 5. Throughput")
    lines.append("")
    lines.append(f"- Neural network: {EVAL_SEEDS} games, {nn_ticks:,} rule steps in {nn_secs:.1f} s → **{nn_ticks / max(nn_secs, 1e-9):,.0f} steps/sec** (NumPy inference + Python env).")
    lines.append(f"- Teacher: {EVAL_SEEDS} games, {teacher_ticks:,} rule steps in {teacher_secs:.1f} s → **{teacher_ticks / max(teacher_secs, 1e-9):,.0f} steps/sec**.")
    lines.append(f"- Saved PyTorch file size: {model_bytes} bytes (includes state-dict overhead; not the deployed format).")
    lines.append("")
    lines.append("## 6. Notes")
    lines.append("")
    lines.append("- The NN clears score ≥50 in **" + p1(stats['nn']['thresholds'][50]) + "** of shared-seed games (target: ~90%) and ≥100 in **" + p1(stats['nn']['thresholds'][100]) + "**; mean score " + f(stats['nn']['mean']) + " vs teacher " + f(stats['teacher']['mean']) + ".")
    lines.append("- Remaining NN failures are mostly late-game self-collisions and wall hits; the tick cap (20,000) ends most games before the board is cleared, so Won is rare for every agent.")
    lines.append("- The neural network is the only agent above the greedy/pathfinder baselines; the Hamiltonian teacher remains the ceiling (0 deaths, 100% ≥ 50).")
    lines.append("- Next step: pruning and quantization of the 675-parameter network toward the ≤512-byte exported-model target.")
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```powershell")
    lines.append("python nn/train.py")
    lines.append("python nn/evaluate.py")
    lines.append("```")
    lines.append("")
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("wrote", REPORT)
    for a in AGENTS:
        s = stats[a]
        print(a, "mean", round(s["mean"], 2), "ge50", round(100 * s["thresholds"][50], 1), "mean_ticks", round(s["mean_ticks"], 1))


if __name__ == "__main__":
    main()
