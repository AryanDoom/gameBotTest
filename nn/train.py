import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from features import FEATURE_COUNT, action_dir, dir_relative, features
from hamiltonian import HamiltonianTeacher
from model import HIDDEN_SIZE, INPUT_SIZE, OUTPUT_SIZE, make_model
from snake_env import PLAYING, Game

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "dataset_v3.npz")
MODEL_PATH = os.path.join(HERE, "model.pt")
META_PATH = os.path.join(HERE, "model_meta.json")

TRAIN_SEED_START = 1000
TRAIN_EPISODES = 100
VAL_SEED_START = 1100
VAL_EPISODES = 20
EPISODE_TICKS = 8000
MAX_TICKS = 20000
SEED = 42
EPOCHS = 100
BATCH = 1024
LR = 3e-3
DAGGER_ROUNDS = 2
DAGGER_SEED_START = 2000
DAGGER_EPISODES = 100
DAGGER_MAX_TICKS = 20000


# teacher rollouts, features before each move and the teachers relative action as the label
def record(seed_start, count, ticks_cap):
    teacher = HamiltonianTeacher()
    xs = []
    ys = []
    for seed in range(seed_start, seed_start + count):
        g = Game(seed)
        ticks = 0
        while g.status == PLAYING and ticks < ticks_cap and ticks < MAX_TICKS:
            d = teacher.choose(g)
            xs.append(features(g))
            ys.append(dir_relative(g.direction, d))
            g.set_direction(d)
            g.step()
            ticks += 1
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


# cache the teacher data, regenerating it is slow and the seeds/splits below pin what it covers
def load_dataset():
    if os.path.exists(CACHE):
        data = np.load(CACHE)
        if (
            "train_x" in data
            and int(data["train_count"]) == TRAIN_EPISODES
            and int(data["val_start"]) == VAL_SEED_START
            and int(data["val_count"]) == VAL_EPISODES
            and int(data["episode_ticks"]) == EPISODE_TICKS
        ):
            return data["train_x"], data["train_y"], data["val_x"], data["val_y"]
    t0 = time.time()
    print("recording teacher data...", flush=True)
    train_x, train_y = record(TRAIN_SEED_START, TRAIN_EPISODES, EPISODE_TICKS)
    val_x, val_y = record(VAL_SEED_START, VAL_EPISODES, EPISODE_TICKS)
    print(
        "recorded",
        len(train_x),
        "train frames,",
        len(val_x),
        "val frames in",
        round(time.time() - t0, 1),
        "s",
        flush=True,
    )
    np.savez(
        CACHE,
        train_x=train_x,
        train_y=train_y,
        val_x=val_x,
        val_y=val_y,
        train_start=np.int64(TRAIN_SEED_START),
        train_count=np.int64(TRAIN_EPISODES),
        val_start=np.int64(VAL_SEED_START),
        val_count=np.int64(VAL_EPISODES),
        episode_ticks=np.int64(EPISODE_TICKS),
    )
    return train_x, train_y, val_x, val_y


def fit_model(xt, yt, xv, yv, device, epochs=EPOCHS):
    torch.manual_seed(SEED)
    model = make_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    n = len(xt)
    best_acc = -1.0
    best_state = None
    last = None
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, BATCH):
            idxs = perm[i : i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(xt[idxs]), yt[idxs])
            loss.backward()
            opt.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                val_logits = model(xv)
                val_acc = (val_logits.argmax(1) == yv).float().mean().item()
                train_acc = (model(xt).argmax(1) == yt).float().mean().item()
                val_loss = loss_fn(val_logits, yv).item()
            last = {
                "epoch": epoch,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "val_loss": val_loss,
            }
            print(
                f"epoch {epoch:3d} train_acc={train_acc:.3f} val_acc={val_acc:.3f} val_loss={val_loss:.3f}",
                flush=True,
            )
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
    # keep the best-val epoch weights, later epochs tend to just overfit the teacher
    model.load_state_dict(best_state)
    return model, best_acc, last, best_state


# pull weights out as plain arrays so dagger rollouts and eval can run without torch
def numpy_weights(model):
    layers = list(model)
    w1 = layers[0].weight.detach().cpu().numpy()
    b1 = layers[0].bias.detach().cpu().numpy()
    w2 = layers[2].weight.detach().cpu().numpy()
    b2 = layers[2].bias.detach().cpu().numpy()
    return w1, b1, w2, b2


def policy_rel(w1, b1, w2, b2, x):
    h = x @ w1.T + b1
    h = np.maximum(h, 0.0)
    logits = h @ w2.T + b2
    return int(np.argmax(logits))


# dagger: let the nn drive, but label visited states with the teacher so it learns its own mistakes
def dagger_collect(model, seed_start, count, ticks_cap):
    w1, b1, w2, b2 = numpy_weights(model)
    teacher = HamiltonianTeacher()
    xs = []
    ys = []
    for seed in range(seed_start, seed_start + count):
        g = Game(seed)
        ticks = 0
        while g.status == PLAYING and ticks < ticks_cap and ticks < MAX_TICKS:
            x = np.asarray(features(g), dtype=np.float32)
            d_teacher = teacher.choose(g)
            y = dir_relative(g.direction, d_teacher)
            xs.append(x)
            ys.append(y)
            rel = policy_rel(w1, b1, w2, b2, x)
            d_nn = action_dir(g.direction, rel)
            g.set_direction(d_nn)
            g.step()
            ticks += 1
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


# seeds are kept apart on purpose: train 1000+, val 1100+, dagger 2000+, eval 0-199, no overlap
def main():
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_x, train_y, val_x, val_y = load_dataset()
    print("dataset:", train_x.shape, "val:", val_x.shape, "device:", device, flush=True)
    assert train_x.shape[1] == FEATURE_COUNT
    xv = torch.tensor(val_x, device=device)
    yv = torch.tensor(val_y, device=device)
    all_x = train_x
    all_y = train_y
    xt = torch.tensor(all_x, device=device)
    yt = torch.tensor(all_y, device=device)
    model, best_acc, last, best_state = fit_model(xt, yt, xv, yv, device)
    print("BC best_val_acc:", round(best_acc, 4), flush=True)
    dagger_frames = 0
    dagger_acc = []
    for rnd in range(1, DAGGER_ROUNDS + 1):
        t0 = time.time()
        dx, dy = dagger_collect(model, DAGGER_SEED_START, DAGGER_EPISODES, DAGGER_MAX_TICKS)
        dagger_frames += len(dx)
        w1, b1, w2, b2 = numpy_weights(model)
        preds = np.argmax(np.maximum(dx @ w1.T + b1, 0.0) @ w2.T + b2, axis=1)
        agree = float((preds == dy).mean())
        dagger_acc.append(agree)
        print(
            f"dagger round {rnd}: {len(dx)} frames from seeds {DAGGER_SEED_START}-{DAGGER_SEED_START + DAGGER_EPISODES - 1}, agreement={agree:.3f}, {round(time.time() - t0, 1)}s",
            flush=True,
        )
        # fold dagger frames into the training set and refit from scratch each round
        all_x = np.concatenate([all_x, dx])
        all_y = np.concatenate([all_y, dy])
        xt = torch.tensor(all_x, device=device)
        yt = torch.tensor(all_y, device=device)
        model, best_acc, last, best_state = fit_model(xt, yt, xv, yv, device)
        print(f"after dagger round {rnd} best_val_acc: {best_acc:.4f}", flush=True)
    # save the best state dict, not the final epoch weights
    torch.save(best_state, MODEL_PATH)
    params = sum(p.numel() for p in model.parameters())
    meta = {
        "input_size": INPUT_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "output_size": OUTPUT_SIZE,
        "params": params,
        "teacher": "hamiltonian-cycle + safe shortcuts",
        "train_seeds": [TRAIN_SEED_START, TRAIN_SEED_START + TRAIN_EPISODES - 1],
        "val_seeds": [VAL_SEED_START, VAL_SEED_START + VAL_EPISODES - 1],
        "train_frames": int(len(train_x)),
        "val_frames": int(len(val_x)),
        "episode_ticks": EPISODE_TICKS,
        "epochs": EPOCHS,
        "batch": BATCH,
        "lr": LR,
        "seed": SEED,
        "dagger_rounds": DAGGER_ROUNDS,
        "dagger_frames": int(dagger_frames),
        "dagger_agreement_before_retrain": dagger_acc,
        "total_frames": int(len(all_x)),
        "best_val_acc": best_acc,
        "last": last,
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    print("saved", MODEL_PATH, "best_val_acc:", round(best_acc, 4), "total frames:", len(all_x), flush=True)


if __name__ == "__main__":
    main()
