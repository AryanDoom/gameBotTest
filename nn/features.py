from snake_env import (
    BOARD_WIDTH,
    BOARD_HEIGHT,
    CELL_COUNT,
    DIRS,
    ROTATE_RIGHT,
    ROTATE_LEFT,
)
from cycle import CYCLE_INDEX

REL_STRAIGHT, REL_RIGHT, REL_LEFT = 0, 1, 2
FEATURE_COUNT = 17


def action_dir(heading, rel):
    if rel == REL_STRAIGHT:
        return heading
    if rel == REL_RIGHT:
        return ROTATE_RIGHT[heading]
    return ROTATE_LEFT[heading]


def dir_relative(heading, d):
    if d == heading:
        return REL_STRAIGHT
    if d == ROTATE_RIGHT[heading]:
        return REL_RIGHT
    if d == ROTATE_LEFT[heading]:
        return REL_LEFT
    raise ValueError("illegal direction")


# 17 floats, mostly relative to heading so the net doesnt have to learn every rotation
def features(g):
    head = g.snake[0]
    heading = g.direction
    head_idx = CYCLE_INDEX[head]
    dx, dy = DIRS[heading]
    # right vector in screen coords (y grows downwards)
    rx, ry = -dy, dx
    apple = g.apple
    if apple is None:
        fwd = 0.0
        rt = 0.0
        apple_cdist = 1.0
    else:
        ex, ey = apple[0] - head[0], apple[1] - head[1]
        fwd = (ex * dx + ey * dy) / 19.0
        rt = (ex * rx + ey * ry) / 19.0
        # distance along the hamiltonian cycle, not euclidean, thats what the teacher uses
        apple_cdist = ((CYCLE_INDEX[apple] - head_idx) % CELL_COUNT) / CELL_COUNT
    tail = g.snake[-1]
    length = len(g.snake)
    tail_cdist = ((CYCLE_INDEX[tail] - head_idx) % CELL_COUNT) / CELL_COUNT
    occupied = set(g.snake)
    out = [
        1.0 if fwd > 0 else 0.0,
        1.0 if fwd < 0 else 0.0,
        1.0 if rt > 0 else 0.0,
        1.0 if rt < 0 else 0.0,
        fwd,
        rt,
        length / CELL_COUNT,
        apple_cdist,
        tail_cdist,
        head[0] / (BOARD_WIDTH - 1),
        head[1] / (BOARD_HEIGHT - 1),
    ]
    for rel in (REL_STRAIGHT, REL_RIGHT, REL_LEFT):
        d = action_dir(heading, rel)
        ddx, ddy = DIRS[d]
        target = (head[0] + ddx, head[1] + ddy)
        if not (0 <= target[0] < BOARD_WIDTH and 0 <= target[1] < BOARD_HEIGHT):
            out += [1.0, 0.0]
            continue
        eating = apple == target
        # tail counts as free unless eating, same rule as the engine
        blocked = target in occupied and not (not eating and target == tail and length > 1)
        # how far along the cycle each move jumps, big jumps are the risky shortcuts
        cdelta = ((CYCLE_INDEX[target] - head_idx) % CELL_COUNT) / CELL_COUNT
        out += [1.0 if blocked else 0.0, cdelta]
    return out
