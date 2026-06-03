# Ricochet Robot

Python script to generate a Ricochet Robot game and compute solutions with `A*` as new target tokens are drawn.

The `A*` heuristic is a relaxed minimum-move distance to the target: it ignores the other robots as blockers and lets the target robot stop anywhere along a visible row or column segment, while still respecting walls. This keeps the heuristic admissible.

## To Run

```bash
python3 ricochet.py
```

Useful options:

```bash
python3 ricochet.py --seed 1 --rounds 8 --max-expansions 1000000
```

## Content

- `ricochet.py` contains the board generator, movement rules, target draw flow, and `A*` solver.
- The classic quadrant positions in `CLASSIC_QUADRANTS` were taken from the [DriftingDroids GitHub repository](https://github.com/smack42/DriftingDroids).
