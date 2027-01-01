from snake_env import (
    CELL_COUNT,
    DIRS,
    PLAYING,
    WON,
    GAME_OVER,
    Game,
    legal_dirs,
)
from features import action_dir


from cycle import CYCLE, CYCLE_INDEX


# the teacher we imitate: stay on the cycle, only shortcut if it cant trap the snake
class HamiltonianTeacher:
    def __init__(self):
        self.order = CYCLE
        self.index = CYCLE_INDEX

    def choose(self, g):
        head = g.snake[0]
        head_i = self.index[head]
        tail = g.snake[-1]
        tail_i = self.index[tail]
        to_tail = (tail_i - head_i) % CELL_COUNT
        if to_tail == 0:
            to_tail = CELL_COUNT
        apple = g.apple
        snake_set = set(g.snake)
        if apple is None:
            apple_dist = CELL_COUNT
        else:
            apple_dist = (self.index[apple] - head_i) % CELL_COUNT
            if apple_dist == 0:
                apple_dist = CELL_COUNT
        # never jump past the tail (would trap the body) or past the apple (would overshoot it)
        limit_dist = min(to_tail, apple_dist)
        best_rel = None
        best_dist = 0
        for rel in (0, 1, 2):
            d = action_dir(g.direction, rel)
            dx, dy = DIRS[d]
            n = (head[0] + dx, head[1] + dy)
            if n not in self.index:
                continue
            ni = self.index[n]
            dist = (ni - head_i) % CELL_COUNT
            if dist == 0 or dist > limit_dist:
                continue
            is_apple = n == apple
            # tail is the only body cell we can land on, and only because it moves away
            if n in snake_set:
                if is_apple:
                    continue
                if n != tail:
                    continue
                if g.length() == 1:
                    continue
            if dist > best_dist:
                best_dist = dist
                best_rel = rel
        if best_rel is not None:
            return action_dir(g.direction, best_rel)
        return self.fallback(g)

    # no safe cycle move found, bail out to the pathfinder scoring instead
    def fallback(self, g):
        from snake_env import move_score

        best = None
        choice = None
        for d in legal_dirs(g):
            sc = move_score(g, d)
            if sc is None:
                continue
            if best is None or sc > best:
                best = sc
                choice = d
        if choice is None:
            return legal_dirs(g)[0]
        return choice


def play_hamiltonian(seed, max_ticks=20000):
    g = Game(seed)
    teacher = HamiltonianTeacher()
    ticks = 0
    status = "Timeout"
    while g.status == PLAYING and ticks < max_ticks:
        d = teacher.choose(g)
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


# quick teacher sanity check over seeds 0..n-1
if __name__ == "__main__":
    import sys
    import time

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    max_ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    t0 = time.time()
    results = [play_hamiltonian(s, max_ticks) for s in range(n)]
    dt = time.time() - t0
    scores = sorted(r[0] for r in results)
    ge50 = sum(1 for r in results if r[0] >= 50) / n
    wins = sum(1 for r in results if r[2] == "Won")
    timeouts = sum(1 for r in results if r[2] == "Timeout")
    deaths = [r for r in results if r[2] not in ("Won", "Timeout")]
    print(
        "seeds", n,
        "mean", round(sum(scores) / n, 2),
        "median", scores[n // 2],
        "min", scores[0],
        "max", scores[-1],
        "ge50", round(ge50 * 100, 1),
        "wins", wins,
        "timeouts", timeouts,
        "deaths", len(deaths),
        "max_ticks", max_ticks,
        "secs", round(dt, 1),
        flush=True,
    )
    if deaths:
        print("first deaths:", deaths[:5])
