# gameBotTest — Classic Snake Development Plan

## Step 1: Minimal Game Skeleton
- Create a single lightweight `index.html` with embedded CSS and JavaScript — no libraries, images, fonts, or external assets.
- Render a canvas-based grid: solid black (`#000`) background, grey (`#888`–`#ccc`) border/UI elements.
- Set up keyboard controls with arrow keys and WASD, preventing the snake from reversing directly into itself.
- **Milestone:** An empty board renders and responds to directional input.

## Step 2: Core Snake Mechanics
- Place a dark green (`#006400`) snake on the grid and move it continuously at a fixed tick rate.
- Spawn a red apple (`#e60000`) on a random unoccupied cell; eating it grows the snake's tail by one segment and increases the score.
- End the game on wall collision or self-collision, with a grey monochrome game-over/score display.
- **Milestone:** Fully playable game — move, eat, grow, score, and game over all work correctly.

## Step 3: Optimization & Polish
- Minimize file size: reuse canvas drawing code, avoid unnecessary DOM elements, keep CSS/JS inline and compact — target a single file under ~10 KB.
- Tune movement speed and ensure responsive, lag-free controls.
- Test growth, collision, food spawning, and restart behavior.
- **Milestone:** Extremely lightweight, self-contained build that runs instantly anywhere.

## Specifications

- **Aesthetic & Palette:** Retro style featuring a solid black background, a dark green snake, a red apple for the fruit, and monochrome map/UI elements rendered in varying shades of grey.
- **Mechanics & Controls:** Authentic original Snake game mechanics (continuous grid-based movement, tail growth upon consuming food, game over on wall or self-collision) and standard directional controls.
- **Constraints:** Maximize file-size optimization to ensure an extremely lightweight build.
