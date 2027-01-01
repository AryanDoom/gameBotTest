use std::env;
use std::time::Instant;
use snake_engine::{
    Direction, Game, Point, Status, StepResult, BOARD_WIDTH, CELL_COUNT,
};

// stops a runaway game looping forever, hitting this just counts as Timeout
const MAX_TICKS: u32 = 20000;
// same LCG constants as the engine so this file needs no extra rng crate
const RNG_MULT: u64 = 6364136223846793005;
const RNG_INC: u64 = 1442695040888963407;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(RNG_MULT).wrapping_add(RNG_INC);
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn legal(g: &Game) -> Vec<Direction> {
    Direction::ALL
        .iter()
        .copied()
        .filter(|&d| d != g.direction.opposite())
        .collect()
}

fn next_head(g: &Game, d: Direction) -> Point {
    let (dx, dy) = d.delta();
    let h = g.head();
    Point::new(h.x + dx, h.y + dy)
}

fn blocks(g: &Game, d: Direction) -> (Point, bool) {
    let n = next_head(g, d);
    let eating = g.apple == Some(n);
    (n, eating)
}

// same tail rule as engine step(), tail only blocks when this move eats
fn safe(g: &Game, d: Direction) -> bool {
    let (n, eating) = blocks(g, d);
    if !n.on_board() {
        return false;
    }
    let limit = if eating { g.length() } else { g.length() - 1 };
    !g.snake.iter().take(limit).any(|&p| p == n)
}

fn idx(p: Point) -> usize {
    (p.y as usize) * (BOARD_WIDTH as usize) + (p.x as usize)
}

fn blocked_grid(g: &Game, d: Direction) -> [bool; CELL_COUNT] {
    let (_, eating) = blocks(g, d);
    let limit = if eating { g.length() } else { g.length() - 1 };
    let mut blocked = [false; CELL_COUNT];
    for &p in g.snake.iter().take(limit) {
        blocked[idx(p)] = true;
    }
    blocked
}

// bfs distance to the apple, snake cells in blocked are treated as walls
fn bfs_dist(from: Point, to: Point, blocked: &[bool; CELL_COUNT]) -> Option<i32> {
    let mut dist = [-1i32; CELL_COUNT];
    let mut queue = std::collections::VecDeque::new();
    let start = idx(from);
    dist[start] = 0;
    queue.push_back(from);
    while let Some(cur) = queue.pop_front() {
        if cur == to {
            return Some(dist[idx(cur)]);
        }
        let cd = dist[idx(cur)];
        for d in Direction::ALL {
            let (dx, dy) = d.delta();
            let np = Point::new(cur.x + dx, cur.y + dy);
            if !np.on_board() {
                continue;
            }
            let ni = idx(np);
            if dist[ni] != -1 || blocked[ni] {
                continue;
            }
            dist[ni] = cd + 1;
            queue.push_back(np);
        }
    }
    None
}

// flood fill count of open cells reachable from the new head, more room usually means safer
fn flood_area(from: Point, blocked: &[bool; CELL_COUNT]) -> i32 {
    let mut seen = [false; CELL_COUNT];
    let mut stack = vec![from];
    let mut count = 0;
    seen[idx(from)] = true;
    while let Some(cur) = stack.pop() {
        count += 1;
        for d in Direction::ALL {
            let (dx, dy) = d.delta();
            let np = Point::new(cur.x + dx, cur.y + dy);
            if !np.on_board() {
                continue;
            }
            let ni = idx(np);
            if seen[ni] || blocked[ni] {
                continue;
            }
            seen[ni] = true;
            stack.push(np);
        }
    }
    count
}

// tuple sorts best first: reachable/eating, then -dist so closer wins, then open area
fn move_score(g: &Game, d: Direction) -> Option<(i32, i32, i32)> {
    if !safe(g, d) {
        return None;
    }
    let (n, eating) = blocks(g, d);
    let blocked = blocked_grid(g, d);
    let area = flood_area(n, &blocked);
    if eating {
        return Some((1, 0, area));
    }
    let apple = g.apple?;
    match bfs_dist(n, apple, &blocked) {
        Some(dist) => Some((1, -dist, area)),
        None => Some((0, 0, area)),
    }
}

fn choose(agent: &str, g: &Game, rng: &mut Rng) -> Direction {
    let dirs = legal(g);
    match agent {
        "random" => dirs[rng.below(dirs.len())],
        // greedy only looks at manhattan distance to the apple, ties chosen randomly
        "greedy" => {
            let safe_dirs: Vec<Direction> = dirs.iter().copied().filter(|&d| safe(g, d)).collect();
            let pool = if safe_dirs.is_empty() { dirs } else { safe_dirs };
            let apple = match g.apple {
                Some(a) => a,
                None => return pool[0],
            };
            let mut best = i32::MAX;
            let mut choices = Vec::new();
            for d in pool {
                let n = next_head(g, d);
                let dist = (n.x - apple.x).abs() + (n.y - apple.y).abs();
                if dist < best {
                    best = dist;
                    choices.clear();
                    choices.push(d);
                } else if dist == best {
                    choices.push(d);
                }
            }
            choices[rng.below(choices.len())]
        }
        // pathfinder scores every legal move with move_score and breaks ties randomly
        "pathfinder" => {
            let mut best: Option<(i32, i32, i32)> = None;
            let mut choices = Vec::new();
            for d in dirs.iter().copied() {
                if let Some(sc) = move_score(g, d) {
                    match best {
                        None => {
                            best = Some(sc);
                            choices.clear();
                            choices.push(d);
                        }
                        Some(b) if sc > b => {
                            best = Some(sc);
                            choices.clear();
                            choices.push(d);
                        }
                        Some(b) if sc == b => choices.push(d),
                        _ => {}
                    }
                }
            }
            // nothing scored safe, fall back to any legal move
            if choices.is_empty() {
                dirs[rng.below(dirs.len())]
            } else {
                choices[rng.below(choices.len())]
            }
        }
        _ => panic!("unknown agent"),
    }
}

fn play(agent: &str, seed: u64) -> (u32, u32, &'static str, u64) {
    let mut g = Game::new(seed);
    // xor keeps agent picks on a separate rng stream from the engine apple rng
    let mut rng = Rng(seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut ticks = 0u32;
    let mut status = "Timeout";
    let mut steps = 0u64;
    while g.status == Status::Playing && ticks < MAX_TICKS {
        let d = choose(agent, &g, &mut rng);
        g.set_direction(d);
        let r = g.step();
        ticks += 1;
        steps += 1;
        match r {
            StepResult::HitWall => status = "HitWall",
            StepResult::HitSelf => status = "HitSelf",
            StepResult::ClearedBoard => status = "Won",
            StepResult::Moved | StepResult::Ate | StepResult::NotPlaying => {}
        }
        if g.status == Status::Won {
            status = "Won";
        }
        if g.status == Status::GameOver && status == "Timeout" {
            status = match r {
                StepResult::HitWall => "HitWall",
                _ => "HitSelf",
            };
        }
    }
    (g.score, ticks, status, steps)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let games: u64 = args.get(1).map(|s| s.parse().unwrap_or(300)).unwrap_or(300);
    let start_seed: u64 = args.get(2).map(|s| s.parse().unwrap_or(0)).unwrap_or(0);
    let agents = ["random", "greedy", "pathfinder"];
    println!("agent,seed,score,ticks,status");
    let mut total_steps = 0u64;
    let t0 = Instant::now();
    for agent in agents {
        for seed in start_seed..start_seed + games {
            let (score, ticks, status, steps) = play(agent, seed);
            total_steps += steps;
            println!("{},{},{},{},{}", agent, seed, score, ticks, status);
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    eprintln!(
        "BENCH total_steps={} elapsed_ms={:.1} steps_per_sec={:.0}",
        total_steps,
        secs * 1000.0,
        total_steps as f64 / secs.max(1e-9)
    );
}
