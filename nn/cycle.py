from snake_env import BOARD_WIDTH, BOARD_HEIGHT


# hamiltonian cycle over the whole 20x20 board, column 0 is the way back down
def build_cycle():
    order = []
    for y in range(BOARD_HEIGHT):
        if y % 2 == 0:
            cols = range(1, BOARD_WIDTH)
        else:
            cols = range(BOARD_WIDTH - 1, 0, -1)
        for x in cols:
            order.append((x, y))
    for y in range(BOARD_HEIGHT - 1, -1, -1):
        order.append((0, y))
    return order


CYCLE = build_cycle()
CYCLE_INDEX = {p: i for i, p in enumerate(CYCLE)}
