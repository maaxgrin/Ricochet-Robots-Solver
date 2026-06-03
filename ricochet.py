from __future__ import annotations

import argparse
import heapq
import random
import time
from dataclasses import dataclass
from typing import Iterable

BOARD_SIZE = 16
ROBOT_COLORS = ("red", "blue", "green", "yellow")
DIRECTIONS = ("up", "right", "down", "left")
WALL_BITS = {"up": 1, "right": 2, "down": 4, "left": 8}
OPPOSITE = {"up": "down", "right": "left", "down": "up", "left": "right"}
DELTA = {"up": (-1, 0), "right": (0, 1), "down": (1, 0), "left": (0, -1)}
COMPASS = {"N": "up", "E": "right", "S": "down", "W": "left"}


@dataclass(frozen=True)
class Target:
    id: str
    color: str
    shape: str
    row: int
    col: int


@dataclass
class Board:
    seed: int
    walls: list[list[int]]
    blocked: set[tuple[int, int]]
    targets: list[Target]
    quadrants: list[str]


@dataclass
class Game:
    board: Board
    robots: dict[str, tuple[int, int]]
    target: Target
    moves: int = 0


@dataclass(frozen=True)
class Action:
    robot: str
    direction: str


def w(col: int, row: int, dirs: str) -> tuple[int, int, str]:
    return col, row, dirs


def t(col: int, row: int, color: str, shape: str) -> tuple[int, int, str, str]:
    return col, row, color, shape


CLASSIC_QUADRANTS = [
    ("1A", [w(1, 0, "E"), w(4, 1, "NW"), w(1, 2, "NE"), w(6, 3, "SE"), w(0, 5, "S"), w(3, 6, "SW"), w(7, 7, "NESW")], [t(4, 1, "red", "circle"), t(1, 2, "green", "triangle"), t(6, 3, "yellow", "hexagon"), t(3, 6, "blue", "square")]),
    ("2A", [w(3, 0, "E"), w(5, 1, "SE"), w(1, 2, "SW"), w(0, 3, "S"), w(6, 4, "NW"), w(2, 6, "NE"), w(7, 7, "NESW")], [t(5, 1, "green", "hexagon"), t(1, 2, "red", "square"), t(6, 4, "yellow", "circle"), t(2, 6, "blue", "triangle")]),
    ("3A", [w(3, 0, "E"), w(5, 2, "SE"), w(0, 4, "S"), w(2, 4, "NE"), w(7, 5, "SW"), w(1, 6, "NW"), w(7, 7, "NESW")], [t(5, 2, "blue", "hexagon"), t(2, 4, "green", "circle"), t(7, 5, "red", "triangle"), t(1, 6, "yellow", "square")]),
    ("4A", [w(3, 0, "E"), w(6, 1, "SW"), w(1, 3, "NE"), w(5, 4, "NW"), w(2, 5, "SE"), w(7, 5, "SE"), w(0, 6, "S"), w(7, 7, "NESW")], [t(6, 1, "blue", "circle"), t(1, 3, "yellow", "triangle"), t(5, 4, "green", "square"), t(2, 5, "red", "hexagon"), t(7, 5, "wildcard", "vortex")]),
    ("1B", [w(4, 0, "E"), w(6, 1, "SE"), w(1, 2, "NW"), w(0, 5, "S"), w(6, 5, "NE"), w(3, 6, "SW"), w(7, 7, "NESW")], [t(6, 1, "yellow", "hexagon"), t(1, 2, "green", "triangle"), t(6, 5, "blue", "square"), t(3, 6, "red", "circle")]),
    ("2B", [w(4, 0, "E"), w(2, 1, "NW"), w(6, 3, "SW"), w(0, 4, "S"), w(4, 5, "NE"), w(1, 6, "SE"), w(7, 7, "NESW")], [t(2, 1, "yellow", "circle"), t(6, 3, "blue", "triangle"), t(4, 5, "red", "square"), t(1, 6, "green", "hexagon")]),
    ("3B", [w(3, 0, "E"), w(1, 1, "SW"), w(6, 2, "NE"), w(2, 4, "SE"), w(0, 5, "S"), w(7, 5, "NW"), w(7, 7, "NESW")], [t(1, 1, "red", "triangle"), t(6, 2, "green", "circle"), t(2, 4, "blue", "hexagon"), t(7, 5, "yellow", "square")]),
    ("4B", [w(4, 0, "E"), w(2, 1, "SE"), w(1, 3, "SW"), w(0, 4, "S"), w(6, 4, "NW"), w(5, 6, "NE"), w(3, 7, "SE"), w(7, 7, "NESW")], [t(2, 1, "red", "hexagon"), t(1, 3, "green", "square"), t(6, 4, "yellow", "triangle"), t(5, 6, "blue", "circle"), t(3, 7, "wildcard", "vortex")]),
    ("1C", [w(1, 0, "E"), w(3, 1, "NW"), w(6, 3, "SE"), w(1, 4, "SW"), w(0, 6, "S"), w(4, 6, "NE"), w(7, 7, "NESW")], [t(3, 1, "green", "triangle"), t(6, 3, "yellow", "hexagon"), t(1, 4, "red", "circle"), t(4, 6, "blue", "square")]),
    ("2C", [w(5, 0, "E"), w(3, 2, "NW"), w(0, 3, "S"), w(5, 3, "SW"), w(2, 4, "NE"), w(4, 5, "SE"), w(7, 7, "NESW")], [t(3, 2, "yellow", "circle"), t(5, 3, "blue", "triangle"), t(2, 4, "red", "square"), t(4, 5, "green", "hexagon")]),
    ("3C", [w(1, 0, "E"), w(4, 1, "NE"), w(1, 3, "SW"), w(0, 5, "S"), w(5, 5, "NW"), w(3, 6, "SE"), w(7, 7, "NESW")], [t(4, 1, "green", "circle"), t(1, 3, "red", "triangle"), t(5, 5, "yellow", "square"), t(3, 6, "blue", "hexagon")]),
    ("4C", [w(2, 0, "E"), w(5, 1, "SW"), w(7, 2, "SE"), w(0, 3, "S"), w(3, 4, "SE"), w(6, 5, "NW"), w(1, 6, "NE"), w(7, 7, "NESW")], [t(5, 1, "blue", "circle"), t(7, 2, "wildcard", "vortex"), t(3, 4, "red", "hexagon"), t(6, 5, "green", "square"), t(1, 6, "yellow", "triangle")]),
    ("1D", [w(5, 0, "E"), w(1, 3, "NW"), w(6, 4, "SE"), w(0, 5, "S"), w(2, 6, "NE"), w(3, 6, "SW"), w(7, 7, "NESW")], [t(1, 3, "red", "circle"), t(6, 4, "yellow", "hexagon"), t(2, 6, "green", "triangle"), t(3, 6, "blue", "square")]),
    ("2D", [w(2, 0, "E"), w(5, 2, "SE"), w(6, 2, "NW"), w(1, 5, "SW"), w(0, 6, "S"), w(4, 7, "NE"), w(7, 7, "NESW")], [t(5, 2, "green", "hexagon"), t(6, 2, "yellow", "circle"), t(1, 5, "red", "square"), t(4, 7, "blue", "triangle")]),
    ("3D", [w(4, 0, "E"), w(0, 2, "S"), w(6, 2, "SE"), w(2, 4, "NE"), w(3, 4, "SW"), w(5, 6, "NW"), w(7, 7, "NESW")], [t(6, 2, "blue", "hexagon"), t(2, 4, "green", "circle"), t(3, 4, "red", "triangle"), t(5, 6, "yellow", "square")]),
    ("4D", [w(4, 0, "E"), w(6, 2, "NW"), w(2, 3, "NE"), w(3, 3, "SW"), w(1, 5, "SE"), w(0, 6, "S"), w(5, 7, "SE"), w(7, 7, "NESW")], [t(6, 2, "yellow", "triangle"), t(2, 3, "blue", "circle"), t(3, 3, "green", "square"), t(1, 5, "red", "hexagon"), t(5, 7, "wildcard", "vortex")]),
]


def create_game(seed: int | None = None) -> Game:
    if seed is None:
        seed = int(time.time() * 1000)
    rng = random.Random(seed)
    board = create_board(seed, rng)
    occupied = {(target.row, target.col) for target in board.targets}
    robots = {}

    for color in ROBOT_COLORS:
        robots[color] = sample_free_cell(board, rng, occupied)
        occupied.add(robots[color])

    return Game(board=board, robots=robots, target=rng.choice(board.targets))


def create_board(seed: int, rng: random.Random) -> Board:
    board = Board(
        seed=seed,
        walls=[[0 for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)],
        blocked={(7, 7), (7, 8), (8, 7), (8, 8)},
        targets=[],
        quadrants=[],
    )
    bases = [0, 1, 2, 3]
    rng.shuffle(bases)

    for quadrant_position, base in enumerate(bases):
        quadrant_index = base + rng.randrange(4) * 4
        add_quadrant(board, quadrant_index, quadrant_position)

    seal_blocked_core(board)
    return board


def add_quadrant(board: Board, quadrant_index: int, quadrant_position: int) -> None:
    name, walls, targets = CLASSIC_QUADRANTS[quadrant_index]
    board.quadrants.append(name)

    for col, row, dirs in walls:
        cell = transform(col, row, quadrant_position)
        for direction in dirs:
            add_wall(board, cell, rotate(COMPASS[direction], quadrant_position))

    for col, row, color, shape in targets:
        row2, col2 = transform(col, row, quadrant_position)
        board.targets.append(Target(f"{name}-{color}-{shape}", color, shape, row2, col2))


def transform(col: int, row: int, quadrant_position: int) -> tuple[int, int]:
    if quadrant_position == 1:
        return col, BOARD_SIZE - 1 - row
    if quadrant_position == 2:
        return BOARD_SIZE - 1 - row, BOARD_SIZE - 1 - col
    if quadrant_position == 3:
        return BOARD_SIZE - 1 - col, row
    return row, col


def rotate(direction: str, quadrant_position: int) -> str:
    index = DIRECTIONS.index(direction)
    return DIRECTIONS[(index + quadrant_position) % len(DIRECTIONS)]


def add_wall(board: Board, position: tuple[int, int], direction: str) -> None:
    if not in_bounds(position):
        return
    row, col = position
    board.walls[row][col] |= WALL_BITS[direction]
    dr, dc = DELTA[direction]
    neighbor = row + dr, col + dc
    if in_bounds(neighbor):
        board.walls[neighbor[0]][neighbor[1]] |= WALL_BITS[OPPOSITE[direction]]


def seal_blocked_core(board: Board) -> None:
    for cell in board.blocked:
        for direction in DIRECTIONS:
            dr, dc = DELTA[direction]
            neighbor = cell[0] + dr, cell[1] + dc
            if neighbor not in board.blocked:
                add_wall(board, cell, direction)


def sample_free_cell(board: Board, rng: random.Random, occupied: set[tuple[int, int]]) -> tuple[int, int]:
    while True:
        cell = rng.randrange(board_size(board)), rng.randrange(board_size(board))
        if cell not in occupied and cell not in board.blocked:
            return cell


def board_size(_board: Board) -> int:
    return BOARD_SIZE


def solve_astar(game: Game, max_expansions: int) -> tuple[list[Action], int, bool]:
    distances = relaxed_distances(game.board, (game.target.row, game.target.col))
    start = robots_key(game.robots)
    nodes = {start: (0, None, None)}
    heap = [(heuristic(game, start, distances), 0, 0, start)]
    expanded = 0
    order = 1

    while heap and expanded < max_expansions:
        _f, g, _order, state = heapq.heappop(heap)
        known_g, _previous, _action = nodes[state]
        if g != known_g:
            continue
        if is_goal(game, state):
            return reconstruct(nodes, state), expanded, True

        expanded += 1
        for action, next_state in legal_successors(game.board, state):
            next_g = g + 1
            previous = nodes.get(next_state)
            if previous is not None and previous[0] <= next_g:
                continue
            nodes[next_state] = (next_g, state, action)
            h = heuristic(game, next_state, distances)
            heapq.heappush(heap, (next_g + h, next_g, order, next_state))
            order += 1

    return [], expanded, False


def relaxed_distances(board: Board, target: tuple[int, int]) -> list[float]:
    distances = [float("inf")] * (BOARD_SIZE * BOARD_SIZE)
    queue = [target]
    distances[position_index(target)] = 0
    head = 0

    while head < len(queue):
        position = queue[head]
        head += 1
        next_distance = distances[position_index(position)] + 1

        for direction in DIRECTIONS:
            current = position
            while not has_wall(board, current, direction):
                dr, dc = DELTA[direction]
                nxt = current[0] + dr, current[1] + dc
                if not in_bounds(nxt) or nxt in board.blocked:
                    break
                current = nxt
                index = position_index(current)
                if next_distance < distances[index]:
                    distances[index] = next_distance
                    queue.append(current)

    return distances


def heuristic(game: Game, state: tuple[tuple[int, int], ...], distances: list[float]) -> int:
    if is_goal(game, state):
        return 0
    colors = ROBOT_COLORS if game.target.color == "wildcard" else (game.target.color,)
    best = min(distances[position_index(state[ROBOT_COLORS.index(color)])] for color in colors)
    return 0 if best == float("inf") else int(best)


def legal_successors(board: Board, state: tuple[tuple[int, int], ...]) -> Iterable[tuple[Action, tuple[tuple[int, int], ...]]]:
    for robot_index, robot in enumerate(ROBOT_COLORS):
        for direction in DIRECTIONS:
            destination = slide_robot(board, state, robot_index, direction)
            if destination != state[robot_index]:
                next_state = list(state)
                next_state[robot_index] = destination
                yield Action(robot, direction), tuple(next_state)


def slide_robot(board: Board, state: tuple[tuple[int, int], ...], robot_index: int, direction: str) -> tuple[int, int]:
    occupied = {position for index, position in enumerate(state) if index != robot_index}
    current = state[robot_index]

    while not has_wall(board, current, direction):
        dr, dc = DELTA[direction]
        nxt = current[0] + dr, current[1] + dc
        if not in_bounds(nxt) or nxt in board.blocked or nxt in occupied:
            break
        current = nxt

    return current


def is_goal(game: Game, state: tuple[tuple[int, int], ...]) -> bool:
    target = game.target.row, game.target.col
    if game.target.color == "wildcard":
        return target in state
    return state[ROBOT_COLORS.index(game.target.color)] == target


def apply_action(game: Game, action: Action) -> None:
    state = robots_key(game.robots)
    robot_index = ROBOT_COLORS.index(action.robot)
    game.robots[action.robot] = slide_robot(game.board, state, robot_index, action.direction)
    game.moves += 1


def reconstruct(nodes: dict, state: tuple[tuple[int, int], ...]) -> list[Action]:
    actions = []
    current = state
    while nodes[current][1] is not None:
        _g, previous, action = nodes[current]
        actions.append(action)
        current = previous
    actions.reverse()
    return actions


def robots_key(robots: dict[str, tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    return tuple(robots[color] for color in ROBOT_COLORS)


def has_wall(board: Board, position: tuple[int, int], direction: str) -> bool:
    row, col = position
    if row == 0 and direction == "up":
        return True
    if row == BOARD_SIZE - 1 and direction == "down":
        return True
    if col == 0 and direction == "left":
        return True
    if col == BOARD_SIZE - 1 and direction == "right":
        return True
    return (board.walls[row][col] & WALL_BITS[direction]) != 0


def in_bounds(position: tuple[int, int]) -> bool:
    row, col = position
    return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE


def position_index(position: tuple[int, int]) -> int:
    return position[0] * BOARD_SIZE + position[1]


def draw_next_target(game: Game, deck: list[Target], rng: random.Random) -> list[Target]:
    if not deck:
        deck = [target for target in game.board.targets if target.id != game.target.id]
        rng.shuffle(deck)
    game.target = deck.pop()
    game.moves = 0
    return deck


def print_round(game: Game, round_index: int) -> None:
    print(f"\nround {round_index + 1}")
    print(f"quadrants: {' '.join(game.board.quadrants)}")
    print(f"target: {game.target.color} {game.target.shape} at ({game.target.row},{game.target.col})")
    print("robots:", " ".join(f"{color[0]}={game.robots[color]}" for color in ROBOT_COLORS))


def run(seed: int, rounds: int, max_expansions: int) -> None:
    rng = random.Random(seed ^ 0x9E3779B9)
    game = create_game(seed)
    deck = [target for target in game.board.targets if target.id != game.target.id]
    rng.shuffle(deck)

    for round_index in range(rounds):
        print_round(game, round_index)
        started = time.perf_counter()
        solution, expanded, solved = solve_astar(game, max_expansions)
        elapsed_ms = round((time.perf_counter() - started) * 1000)

        if not solved:
            print(f"not found after {expanded} states ({elapsed_ms} ms)")
            return

        print(f"solution: {len(solution)} moves, {expanded} states, {elapsed_ms} ms")
        print(" ".join(f"{action.robot[0]}{action.direction[0]}" for action in solution))
        for action in solution:
            apply_action(game, action)

        if round_index < rounds - 1:
            deck = draw_next_target(game, deck, rng)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ricochet Robot terminal solver.")
    parser.add_argument("--seed", type=int, default=20260603)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--max-expansions", type=int, default=1_000_000)
    args = parser.parse_args()
    run(args.seed, args.rounds, args.max_expansions)


if __name__ == "__main__":
    main()
