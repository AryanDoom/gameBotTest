from collections import deque

BOARD_WIDTH = 20
BOARD_HEIGHT = 20
INITIAL_LENGTH = 3
START_X = 10
START_Y = 10
CELL_COUNT = BOARD_WIDTH * BOARD_HEIGHT
SCORE_PER_APPLE = 1
# same LCG as the Rust engine, has to match exactly or seeds and parity checks drift
RNG_MULT = 6364136223846793005
RNG_INC = 1442695040888963407
MASK = (1 << 64) - 1

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
DIRS = ((0, -1), (0, 1), (-1, 0), (1, 0))
OPPOSITE = (1, 0, 3, 2)
ROTATE_RIGHT = {RIGHT: DOWN, DOWN: LEFT, LEFT: UP, UP: RIGHT}
ROTATE_LEFT = {RIGHT: UP, UP: LEFT, LEFT: DOWN, DOWN: RIGHT}

PLAYING = "Playing"
GAME_OVER = "GameOver"
WON = "Won"


class Game:
    def __init__(self, seed):
        self.snake = deque((START_X - i, START_Y) for i in range(INITIAL_LENGTH))
        self.direction = RIGHT
        self.pending_direction = RIGHT
        self.apple = None
        self.score = 0
        self.status = PLAYING
        self.rng_state = seed & MASK
        self.spawn_apple()

    def head(self):
        return self.snake[0]

    def length(self):
        return len(self.snake)

    def next_random(self):
        self.rng_state = (self.rng_state * RNG_MULT + RNG_INC) & MASK
        return self.rng_state

    def spawn_apple(self):
        occupied = set(self.snake)
        free = [
            (x, y)
            for y in range(BOARD_HEIGHT)
            for x in range(BOARD_WIDTH)
            if (x, y) not in occupied
        ]
        if not free:
            self.apple = None
            self.status = WON
            return
        # pick from free cells only, so the apple never spawns on the snake
        self.apple = free[self.next_random() % len(free)]

    # turns go to pending and apply on step, a direct reversal is just ignored
    def set_direction(self, d):
        if self.status != PLAYING:
            return False
        if d == OPPOSITE[self.direction]:
            return False
        self.pending_direction = d
        return True

    def safe(self, d):
        hx, hy = self.snake[0]
        dx, dy = DIRS[d]
        nx, ny = hx + dx, hy + dy
        if nx < 0 or ny < 0 or nx >= BOARD_WIDTH or ny >= BOARD_HEIGHT:
            return False
        eating = self.apple == (nx, ny)
        # tail cell is ok to enter since it vacates this tick, unless eating grows the snake
        limit = len(self.snake) if eating else len(self.snake) - 1
        for i in range(limit):
            if self.snake[i] == (nx, ny):
                return False
        return True

    def step(self):
        if self.status != PLAYING:
            return "NotPlaying"
        self.direction = self.pending_direction
        dx, dy = DIRS[self.direction]
        hx, hy = self.snake[0]
        nx, ny = hx + dx, hy + dy
        if nx < 0 or ny < 0 or nx >= BOARD_WIDTH or ny >= BOARD_HEIGHT:
            self.status = GAME_OVER
            return "HitWall"
        eating = self.apple == (nx, ny)
        limit = len(self.snake) if eating else len(self.snake) - 1
        for i in range(limit):
            if self.snake[i] == (nx, ny):
                self.status = GAME_OVER
                return "HitSelf"
        self.snake.appendleft((nx, ny))
        if eating:
            self.score += SCORE_PER_APPLE
            self.spawn_apple()
            return "ClearedBoard" if self.status == WON else "Ate"
        self.snake.pop()
        return "Moved"


class Rng:
    def __init__(self, seed):
        self.state = seed & MASK

    def next(self):
        self.state = (self.state * RNG_MULT + RNG_INC) & MASK
        return self.state

    def below(self, n):
        return self.next() % n


def legal_dirs(g):
    return [d for d in (UP, DOWN, LEFT, RIGHT) if d != OPPOSITE[g.direction]]


def _idx(p):
    return p[1] * BOARD_WIDTH + p[0]


# same tail-vacating rule as safe(), whole body blocks when the move eats
def _blocked_grid(g, d):
    dx, dy = DIRS[d]
    nx, ny = g.snake[0][0] + dx, g.snake[0][1] + dy
    eating = g.apple == (nx, ny)
    limit = g.length() if eating else g.length() - 1
    blocked = [False] * CELL_COUNT
    for i in range(limit):
        p = g.snake[i]
        blocked[_idx(p)] = True
    return blocked


def _bfs_dist(start, target, blocked):
    dist = [-1] * CELL_COUNT
    si = _idx(start)
    dist[si] = 0
    queue = [start]
    qi = 0
    while qi < len(queue):
        cur = queue[qi]
        qi += 1
        if cur == target:
            return dist[_idx(cur)]
        cd = dist[_idx(cur)]
        cx, cy = cur
        for dx, dy in DIRS:
            nx, ny = cx + dx, cy + dy
            if nx < 0 or ny < 0 or nx >= BOARD_WIDTH or ny >= BOARD_HEIGHT:
                continue
            np_ = (nx, ny)
            ni = _idx(np_)
            if dist[ni] != -1 or blocked[ni]:
                continue
            dist[ni] = cd + 1
            queue.append(np_)
    return None


def _flood_area(start, blocked):
    seen = [False] * CELL_COUNT
    stack = [start]
    seen[_idx(start)] = True
    count = 0
    while stack:
        cx, cy = stack.pop()
        count += 1
        for dx, dy in DIRS:
            nx, ny = cx + dx, cy + dy
            if nx < 0 or ny < 0 or nx >= BOARD_WIDTH or ny >= BOARD_HEIGHT:
                continue
            np_ = (nx, ny)
            ni = _idx(np_)
            if seen[ni] or blocked[ni]:
                continue
            seen[ni] = True
            stack.append(np_)
    return count


# pathfinder scoring: can still reach the apple first, then closer, then more open space
def move_score(g, d):
    if not g.safe(d):
        return None
    dx, dy = DIRS[d]
    n = (g.snake[0][0] + dx, g.snake[0][1] + dy)
    eating = g.apple == n
    blocked = _blocked_grid(g, d)
    area = _flood_area(n, blocked)
    if eating:
        return (1, 0, area)
    if g.apple is None:
        return (1, 0, area)
    dist = _bfs_dist(n, g.apple, blocked)
    if dist is None:
        return (0, 0, area)
    return (1, -dist, area)


# dumb baseline, just shrink manhattan distance to the apple with no lookahead
def greedy_action(g, rng):
    dirs = legal_dirs(g)
    safe_dirs = [d for d in dirs if g.safe(d)]
    pool = safe_dirs if safe_dirs else dirs
    if g.apple is None:
        return pool[0]
    ax, ay = g.apple
    best = None
    choices = []
    for d in pool:
        dx, dy = DIRS[d]
        n = (g.snake[0][0] + dx, g.snake[0][1] + dy)
        dist = abs(n[0] - ax) + abs(n[1] - ay)
        if best is None or dist < best:
            best = dist
            choices = [d]
        elif dist == best:
            choices.append(d)
    return choices[rng.below(len(choices))]


def pathfinder_choice(g, rng):
    dirs = legal_dirs(g)
    best = None
    choices = []
    for d in dirs:
        sc = move_score(g, d)
        if sc is None:
            continue
        if best is None or sc > best:
            best = sc
            choices = [d]
        elif sc == best:
            choices.append(d)
    if not choices:
        return dirs[rng.below(len(dirs))]
    return choices[rng.below(len(choices))]


def play(agent, seed, max_ticks=20000):
    g = Game(seed)
    # separate rng for tie breaks so agent choices dont shift where apples spawn
    rng = Rng(seed ^ 0x9E3779B97F4A7C15)
    ticks = 0
    status = "Timeout"
    while g.status == PLAYING and ticks < max_ticks:
        if agent == "greedy":
            d = greedy_action(g, rng)
        elif agent == "pathfinder":
            d = pathfinder_choice(g, rng)
        else:
            raise ValueError(agent)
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


# parity check against the Rust survey csv, score and ticks should match exactly
if __name__ == "__main__":
    import csv
    import sys
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
    rows = {}
    with open("experiments/survey_raw.csv") as f:
        for row in csv.DictReader(f):
            rows[(row["agent"], int(row["seed"]))] = (int(row["score"]), int(row["ticks"]), row["status"])
    ok = True
    for agent in ("greedy", "pathfinder"):
        for seed in seeds:
            mine = play(agent, seed)
            theirs = rows[(agent, seed)]
            if mine != theirs:
                ok = False
                print("MISMATCH", agent, seed, "py=", mine, "rust=", theirs)
    print("parity:", "PASS" if ok else "FAIL", "seeds", len(seeds), "agents greedy,pathfinder")
