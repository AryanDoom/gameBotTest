import torch.nn as nn

INPUT_SIZE = 17
HIDDEN_SIZE = 32
OUTPUT_SIZE = 3


def make_model():
    return nn.Sequential(
        nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
        nn.ReLU(),
        nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE),
    )
