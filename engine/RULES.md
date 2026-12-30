# Snake Engine Rules

I wrote this down before I trusted anything built on top of the game, and I think that order mattered. A rules engine that lives only in someone's head tends to drift — a corner case gets decided differently in the harness than in the tests than in the training code, and suddenly comparisons stop meaning what you think they mean. So this file is the spec, and `engine/src/lib.rs` is an implementation of it. When the two disagree, I'm not entirely sure which one has been wrong historically, but my intention is that this document wins, and the tests exist to keep the code honest against it.

## The board

The board is 20 by 20 cells — 400 in total — and every cell is one of three things: empty, snake, or apple. Coordinates run `x` from 0 to 19 left to right and `y` from 0 to 19 top to bottom. I don't think there's much to argue about here, though I did choose 20x20 partly by feel. It's big enough that a game can run long and get genuinely difficult late, and small enough that a perfect game — filling all 400 cells — is at least conceivable, which matters for the teacher later.

## Starting state

`Game::new(seed)` begins every game the same way, given the same seed. The snake is 3 segments long, sitting horizontally on row `y = 10`: head at `(10, 10)`, then `(9, 10)`, then the tail at `(8, 10)`. It's heading right, and the pending direction is also right, so the first tick moves it right unless something else has been queued. Score starts at 0, status is Playing, and one apple is already on the board — spawned during construction, using the seed, by the rules described under apple spawning below.

I use `restart(seed)` for the same reset rather than a separate code path, which sounds minor but mattered to me: a restart that reconstructs the game through the exact same constructor can't quietly drift from a fresh start.

## A tick, in order

Each call to `step()` applies the following in this order, and the order is doing real work, so I wrote it down rather than leaving it in the code for someone to reverse-engineer.

First, if the game isn't Playing, nothing happens and `step` returns `NotPlaying`. This makes extra steps harmless, which I wanted — harnesses shouldn't need to guard every call.

Second, the heading becomes the pending direction. Direction changes only ever take effect here, at the boundary of a tick, never mid-tick. This sounds like a small thing, but it eliminates a whole class of "the input arrived at an awkward moment" inconsistencies.

Third, the new head cell is computed: current head plus the heading's delta — up `(0,-1)`, down `(0,1)`, left `(-1,0)`, right `(1,0)`.

Fourth, the wall rule. If that new head is off the board, the game ends immediately: status becomes GameOver, the result is `HitWall`, and no movement occurs. I want to be precise about "no movement occurs" because agents and tests both depend on the snake being exactly where it was.

Fifth, we work out whether the snake is eating — whether the new head equals the apple's cell. This has to be settled before self-collision, because it changes what counts as solid, which is the next rule.

Sixth, self-collision. The new head must not land on any snake segment, with one exception: the tail segment, on the same tick, when the snake is not eating. The reasoning is that the tail vacates its cell on that tick, so moving into it is legal — chase-your-tail moves are a real and necessary part of playing well in a crowded board. But if the snake is eating, the tail does not vacate (the snake grows instead of shedding), so the tail cell is solid, and eating into your own tail is a self-collision. I tested all three of these cases separately because they're easy to get subtly wrong, and a wrong version here would make certain safe strategies look lethal or certain lethal ones look safe.

Seventh, the move itself: the new head is pushed onto the front of the snake.

Eighth, the consequence. If eating, score increases by 1, a new apple is spawned, and the result is `Ate`. If not eating, the tail is removed and the result is `Moved`. (There is one wrinkle: if eating fills the last free cell, the result is `ClearedBoard` instead, which is the ninth rule.)

Ninth, the board-clear rule. If eating leaves no free cell anywhere, no apple is spawned, the status becomes Won, and the result is `ClearedBoard`. This is the rarest outcome in the whole system — the tick caps in my evaluations usually end games long before the board fills — but the rules have to say something about it, and "the snake won by occupying everything" seemed like the honest answer.

## Direction input

`set_direction` is where players and agents talk to the engine, and it has three opinions worth recording. It's ignored entirely while the game isn't Playing (returns `false`). It rejects reversals: an input opposite to the snake's current heading is refused and `false` is returned. And any other direction is accepted, replaces whatever was pending, and returns `true` — so if several inputs arrive before a tick, the most recent accepted one wins. As noted under ticks, none of this takes effect until the next tick begins. The snake itself never stops or slows down; it moves every tick until the game ends, one way or the other.

The no-reversal rule is easy to have opinions about — in a real game a human mashing keys can reverse into themselves and die, and that's arguably fair. But for agents I found it clarifying: with reversal impossible, there are only ever three meaningful choices at each tick (straight, left, right), which is exactly the action space the neural network later uses. Whether that's a simplification that makes the problem easier than "real" Snake is a fair question, and I don't have a settled answer. It does make the problem cleaner to reason about, and cleaner to compare agents on, and I decided that was worth more to me than the extra failure mode.

## Apple spawning

Apples are where determinism lives or dies, so this part I tried to make boring on purpose. The free cells are all 400 cells not occupied by the snake, taken in row-major order (`y` ascending, then `x`). If there are none, the apple becomes `None` and the status becomes Won. Otherwise I draw the next number from a 64-bit linear congruential generator and pick the cell at index `random % free_count` in that ordered list.

The generator is `state = state * 6364136223846793005 + 1442695040888963407`, wrapping in 64-bit arithmetic, with the initial state set to the seed. The default seed is `0x5EED5EED5EED5EED` when a caller doesn't care. Because the sequence depends only on the seed and the free-cell counts along the way, the same seed always produces the same apple sequence and therefore the same game, given the same decisions. An apple never spawns on the snake and is always on the board; both are tests rather than hopes.

I chose an LCG knowing full well it's not a good random number generator by statistical standards. That was the point. I didn't need good randomness, I needed reproducible randomness that a Python port could match bit-for-bit without sharing a library. The parity between the Rust engine and the Python port depends on this being exactly reproducible, and so far that's held.

## Scoring and endings

Scoring is as plain as it gets: +1 per apple, starting at 0, never decreasing. The game ends in one of two ways — GameOver, by wall or by self-collision, or Won, by filling the board. Once either has happened, further `step` calls return `NotPlaying` and change nothing. And `restart(seed)` resets everything to the initial state for a new seed.

## What the engine exposes

The API surface is deliberately small: `Game::new(seed)`, `restart(seed)`, `set_direction(Direction) -> bool`, `step() -> StepResult`, `head()`, and `length()`. The public fields are `snake` (head first), `direction`, `pending_direction`, `apple`, `score`, and `status`. And `StepResult` is one of `Moved`, `Ate`, `ClearedBoard`, `HitWall`, `HitSelf`, or `NotPlaying`.

I removed `is_playing()` and `is_over()` helpers during a cleanup, having checked that nothing called them — `status` is public, and two extra ways to ask the same question seemed like surface area without a purpose. If that turns out to have been wrong, they'll be easy to add back, but I don't expect to miss them.
