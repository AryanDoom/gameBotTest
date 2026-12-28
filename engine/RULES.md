# Snake Engine Rules — Explicit Specification

## Board
- Grid of **20 x 20** cells. Coordinates: `x` 0..19 left to right, `y` 0..19 top to bottom.
- Total cells: 400. Every cell is either empty, snake, or apple.

## Initial state (`Game::new(seed)`)
- Snake is 3 segments long, horizontally centered at row `y = 10`.
- Head at `(10, 10)`; body toward the left: `(9, 10)`, tail at `(8, 10)`.
- Heading: **Right**. Pending direction: **Right**.
- Score: 0. Status: Playing.
- One apple is spawned immediately using the seed (rules below).

## Tick (`step`)
Each tick applies these rules in order:

1. If status is not Playing, do nothing and return `NotPlaying`.
2. The heading becomes the pending direction.
3. New head = current head + heading delta. Up `(0,-1)`, Down `(0,1)`, Left `(-1,0)`, Right `(1,0)`.
4. **Wall rule:** if the new head is off the board, the game ends (status `GameOver`, result `HitWall`). No movement occurs.
5. **Eating rule:** the snake eats if the new head equals the apple's cell.
6. **Self-collision rule:** the new head must not occupy any snake segment, **except** the tail segment on the same tick when not eating (the tail vacates its cell on that tick).
   - If eating, the tail does NOT vacate, so the tail cell is solid.
   - Collision ends the game (status `GameOver`, result `HitSelf`). No movement occurs.
7. Move: the new head is pushed to the front of the snake.
8. If eating: score += 1, a new apple is spawned, result `Ate`.
   If not eating: the tail is removed, result `Moved`.
9. **Board-clear rule:** if eating leaves no free cell, no apple is spawned, status becomes `Won`, result `ClearedBoard`.

## Direction input (`set_direction`)
- Ignored while status is not Playing (returns `false`).
- **No reversal:** an input equal to the opposite of the snake's current heading is rejected and ignored (returns `false`).
- Any other direction is accepted and replaces the pending direction (returns `true`). The most recent accepted input before a tick wins.
- Direction changes take effect on the next tick, never mid-tick.
- The snake never stops or slows; it moves every tick until game over or win.

## Apple spawning
- Free cells = all 400 cells not occupied by the snake, ordered row-major (`y` ascending, then `x` ascending).
- Free count = 0: apple becomes `None`, status `Won`.
- Otherwise: draw the next number from a 64-bit linear congruential generator and pick free cell `random % free_count`.
- Generator: `state = state * 6364136223846793005 + 1442695040888963407` (wrapping 64-bit). Initial state = seed. Seed `0x5EED5EED5EED5EED` is the default.
- The same seed therefore always yields the same apple sequence.
- An apple never spawns on the snake and always spawns on the board.

## Scoring
- +1 point per apple eaten. Score starts at 0 and never decreases.

## End states
- `GameOver` — on wall hit or self-collision. Further `step` calls return `NotPlaying`.
- `Won` — snake fills all 400 cells. Further `step` calls return `NotPlaying`.
- `restart(seed)` resets the game to the initial state with the given seed.

## API surface
- `Game::new(seed)`, `restart(seed)`, `set_direction(Direction) -> bool`, `step() -> StepResult`, `head()`, `length()`, `is_playing()`, `is_over()`.
- Public fields: `snake` (head first), `direction`, `pending_direction`, `apple`, `score`, `status`.
- `StepResult`: `Moved`, `Ate`, `ClearedBoard`, `HitWall`, `HitSelf`, `NotPlaying`.
