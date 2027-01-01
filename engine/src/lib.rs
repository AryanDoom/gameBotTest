use std::collections::VecDeque;

pub const BOARD_WIDTH: i32 = 20;
pub const BOARD_HEIGHT: i32 = 20;
pub const CELL_COUNT: usize = (BOARD_WIDTH as usize) * (BOARD_HEIGHT as usize);
pub const INITIAL_LENGTH: usize = 3;
pub const START_X: i32 = 10;
pub const START_Y: i32 = 10;
pub const SCORE_PER_APPLE: u32 = 1;
pub const DEFAULT_SEED: u64 = 0x5EED_5EED_5EED_5EED;
// LCG rng, wrapping math below keeps it simple and seed-deterministic
const RNG_MULTIPLIER: u64 = 6364136223846793005;
const RNG_INCREMENT: u64 = 1442695040888963407;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Direction {
    Up,
    Down,
    Left,
    Right,
}

impl Direction {
    pub const ALL: [Direction; 4] = [
        Direction::Up,
        Direction::Down,
        Direction::Left,
        Direction::Right,
    ];

    pub fn delta(self) -> (i32, i32) {
        match self {
            Direction::Up => (0, -1),
            Direction::Down => (0, 1),
            Direction::Left => (-1, 0),
            Direction::Right => (1, 0),
        }
    }

    pub fn opposite(self) -> Direction {
        match self {
            Direction::Up => Direction::Down,
            Direction::Down => Direction::Up,
            Direction::Left => Direction::Right,
            Direction::Right => Direction::Left,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

impl Point {
    pub fn new(x: i32, y: i32) -> Point {
        Point { x, y }
    }

    pub fn on_board(self) -> bool {
        self.x >= 0 && self.y >= 0 && self.x < BOARD_WIDTH && self.y < BOARD_HEIGHT
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    Playing,
    GameOver,
    Won,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StepResult {
    Moved,
    Ate,
    ClearedBoard,
    HitWall,
    HitSelf,
    NotPlaying,
}

#[derive(Clone, Debug)]
pub struct Game {
    pub snake: VecDeque<Point>,
    pub direction: Direction,
    pub pending_direction: Direction,
    pub apple: Option<Point>,
    pub score: u32,
    pub status: Status,
    rng_state: u64,
}

impl Game {
    pub fn new(seed: u64) -> Game {
        let mut snake = VecDeque::with_capacity(CELL_COUNT);
        for i in 0..INITIAL_LENGTH as i32 {
            snake.push_back(Point::new(START_X - i, START_Y));
        }
        let mut game = Game {
            snake,
            direction: Direction::Right,
            pending_direction: Direction::Right,
            apple: None,
            score: 0,
            status: Status::Playing,
            rng_state: seed,
        };
        game.spawn_apple();
        game
    }

    pub fn restart(&mut self, seed: u64) {
        *self = Game::new(seed);
    }

    pub fn head(&self) -> Point {
        *self.snake.front().expect("snake is never empty")
    }

    pub fn length(&self) -> usize {
        self.snake.len()
    }

    // pending_direction is just queued input, step() applies it once per tick
    // check against current direction, not pending, so two turns in one tick can't sneak in a 180
    pub fn set_direction(&mut self, direction: Direction) -> bool {
        if self.status != Status::Playing {
            return false;
        }
        // reversing into yourself would be instant death, so ignore it
        if direction == self.direction.opposite() {
            return false;
        }
        self.pending_direction = direction;
        true
    }

    pub fn step(&mut self) -> StepResult {
        if self.status != Status::Playing {
            return StepResult::NotPlaying;
        }
        self.direction = self.pending_direction;
        let (dx, dy) = self.direction.delta();
        let head = self.head();
        let next = Point::new(head.x + dx, head.y + dy);
        if !next.on_board() {
            self.status = Status::GameOver;
            return StepResult::HitWall;
        }
        let eating = self.apple == Some(next);
        // tail cell frees up this tick unless eating, so only count it as blocking when eating
        let blocking_len = if eating {
            self.snake.len()
        } else {
            self.snake.len() - 1
        };
        if self.snake.iter().take(blocking_len).any(|&p| p == next) {
            self.status = Status::GameOver;
            return StepResult::HitSelf;
        }
        self.snake.push_front(next);
        if eating {
            self.score += SCORE_PER_APPLE;
            self.spawn_apple();
            if self.status == Status::Won {
                StepResult::ClearedBoard
            } else {
                StepResult::Ate
            }
        } else {
            self.snake.pop_back();
            StepResult::Moved
        }
    }

    fn next_random(&mut self) -> u64 {
        self.rng_state = self
            .rng_state
            .wrapping_mul(RNG_MULTIPLIER)
            .wrapping_add(RNG_INCREMENT);
        self.rng_state
    }

    // pick from free cells only, no free cells left means the snake filled the board and won
    fn spawn_apple(&mut self) {
        let mut free: Vec<Point> = Vec::new();
        for y in 0..BOARD_HEIGHT {
            for x in 0..BOARD_WIDTH {
                let p = Point::new(x, y);
                if !self.snake.contains(&p) {
                    free.push(p);
                }
            }
        }
        if free.is_empty() {
            self.apple = None;
            self.status = Status::Won;
        } else {
            let idx = (self.next_random() % free.len() as u64) as usize;
            self.apple = Some(free[idx]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game_with(snake: &[(i32, i32)], direction: Direction) -> Game {
        let mut g = Game::new(DEFAULT_SEED);
        g.snake = snake.iter().map(|&(x, y)| Point::new(x, y)).collect();
        g.direction = direction;
        g.pending_direction = direction;
        g.apple = Some(Point::new(0, 0));
        g
    }

    #[test]
    fn initial_state_matches_rules() {
        let g = Game::new(DEFAULT_SEED);
        assert_eq!(g.length(), INITIAL_LENGTH);
        assert_eq!(g.head(), Point::new(10, 10));
        assert_eq!(
            g.snake.iter().copied().collect::<Vec<_>>(),
            vec![Point::new(10, 10), Point::new(9, 10), Point::new(8, 10)]
        );
        assert_eq!(g.direction, Direction::Right);
        assert_eq!(g.score, 0);
        assert_eq!(g.status, Status::Playing);
        let apple = g.apple.expect("apple exists");
        assert!(apple.on_board());
        assert!(!g.snake.contains(&apple));
    }

    #[test]
    fn step_moves_forward_and_keeps_length() {
        let mut g = game_with(&[(10, 10), (9, 10), (8, 10)], Direction::Right);
        assert_eq!(g.step(), StepResult::Moved);
        assert_eq!(g.head(), Point::new(11, 10));
        assert_eq!(g.length(), 3);
        assert_eq!(
            g.snake.iter().copied().collect::<Vec<_>>(),
            vec![Point::new(11, 10), Point::new(10, 10), Point::new(9, 10)]
        );
    }

    #[test]
    fn reversal_is_rejected() {
        let mut g = Game::new(DEFAULT_SEED);
        assert!(!g.set_direction(Direction::Left));
        assert_eq!(g.step(), StepResult::Moved);
        assert_eq!(g.head(), Point::new(11, 10));
        assert_eq!(g.direction, Direction::Right);
    }

    #[test]
    fn turn_applies_on_next_step_only() {
        let mut g = Game::new(DEFAULT_SEED);
        assert!(g.set_direction(Direction::Up));
        assert_eq!(g.head(), Point::new(10, 10));
        assert_eq!(g.step(), StepResult::Moved);
        assert_eq!(g.head(), Point::new(10, 9));
        assert_eq!(g.step(), StepResult::Moved);
        assert_eq!(g.head(), Point::new(10, 8));
    }

    #[test]
    fn double_turn_within_one_tick_keeps_latest_valid_input() {
        let mut g = Game::new(DEFAULT_SEED);
        assert!(g.set_direction(Direction::Up));
        assert!(!g.set_direction(Direction::Left));
        assert!(g.set_direction(Direction::Down));
        assert_eq!(g.step(), StepResult::Moved);
        assert_eq!(g.head(), Point::new(10, 11));
    }

    #[test]
    fn eating_grows_snake_and_scores() {
        let mut g = game_with(&[(10, 10), (9, 10), (8, 10)], Direction::Right);
        g.apple = Some(Point::new(11, 10));
        assert_eq!(g.step(), StepResult::Ate);
        assert_eq!(g.length(), 4);
        assert_eq!(g.score, SCORE_PER_APPLE);
        assert_eq!(
            g.snake.iter().copied().collect::<Vec<_>>(),
            vec![
                Point::new(11, 10),
                Point::new(10, 10),
                Point::new(9, 10),
                Point::new(8, 10)
            ]
        );
        let apple = g.apple.expect("new apple exists");
        assert!(apple.on_board());
        assert!(!g.snake.contains(&apple));
    }

    #[test]
    fn food_never_spawns_on_snake() {
        for seed in 0..200u64 {
            let g = Game::new(seed);
            let apple = g.apple.expect("apple exists");
            assert!(!g.snake.contains(&apple));
        }
    }

    #[test]
    fn same_seed_same_apple() {
        let a = Game::new(12345);
        let b = Game::new(12345);
        assert_eq!(a.apple, b.apple);
    }

    #[test]
    fn wall_collision_ends_game() {
        let mut g = game_with(&[(19, 5)], Direction::Right);
        assert_eq!(g.step(), StepResult::HitWall);
        assert_eq!(g.status, Status::GameOver);
        assert_eq!(g.step(), StepResult::NotPlaying);
    }

    #[test]
    fn self_collision_ends_game() {
        let mut g = game_with(
            &[(10, 10), (10, 11), (11, 11), (11, 10), (12, 10)],
            Direction::Right,
        );
        assert_eq!(g.step(), StepResult::HitSelf);
        assert_eq!(g.status, Status::GameOver);
    }

    #[test]
    fn moving_into_vacating_tail_is_legal() {
        let mut g = game_with(
            &[(10, 10), (10, 11), (11, 11), (11, 10)],
            Direction::Right,
        );
        assert_eq!(g.step(), StepResult::Moved);
        assert_eq!(g.head(), Point::new(11, 10));
        assert_eq!(g.length(), 4);
    }

    #[test]
    fn tail_does_not_vacate_when_eating() {
        let mut g = game_with(
            &[(10, 10), (9, 10), (9, 11), (10, 11)],
            Direction::Right,
        );
        g.apple = Some(Point::new(11, 10));
        assert_eq!(g.step(), StepResult::Ate);
        assert_eq!(g.length(), 5);
        assert_eq!(g.score, 1);
        assert_eq!(g.snake.back(), Some(&Point::new(10, 11)));
    }

    #[test]
    fn eating_into_tail_cell_is_self_collision() {
        let mut g = game_with(
            &[(10, 10), (10, 11), (11, 11), (11, 10)],
            Direction::Right,
        );
        g.apple = Some(Point::new(11, 10));
        assert_eq!(g.step(), StepResult::HitSelf);
        assert_eq!(g.status, Status::GameOver);
    }

    #[test]
    fn cleared_board_sets_won() {
        let mut g = game_with(&[(0, 0)], Direction::Right);
        g.snake = VecDeque::new();
        g.snake.push_back(Point::new(0, 0));
        for y in 0..BOARD_HEIGHT {
            for x in 0..BOARD_WIDTH {
                let p = Point::new(x, y);
                if p != Point::new(0, 0) && p != Point::new(1, 0) {
                    g.snake.push_back(p);
                }
            }
        }
        g.apple = Some(Point::new(1, 0));
        assert_eq!(g.step(), StepResult::ClearedBoard);
        assert_eq!(g.status, Status::Won);
        assert_eq!(g.length(), CELL_COUNT);
        assert_eq!(g.apple, None);
    }

    #[test]
    fn restart_resets_state() {
        let mut g = Game::new(DEFAULT_SEED);
        g.step();
        g.score = 9;
        g.status = Status::GameOver;
        g.restart(7);
        assert_eq!(g.score, 0);
        assert_eq!(g.status, Status::Playing);
        assert_eq!(g.length(), INITIAL_LENGTH);
        assert_eq!(g.head(), Point::new(10, 10));
        assert_eq!(g.apple, Game::new(7).apple);
    }
}
