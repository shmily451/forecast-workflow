#!/usr/bin/env python3
"""Generate a tiny synthetic track dataset so the workflow can be tried end to end.

    python examples/make_demo_data.py --output examples/demo_raw.csv --tracks 8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a synthetic track CSV")
    parser.add_argument("--output", type=Path, default=Path("examples/demo_raw.csv"))
    parser.add_argument("--tracks", type=int, default=8)
    parser.add_argument("--points", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    rows = ["track_id,time,x,y,z"]
    for track in range(args.tracks):
        position = rng.normal(0.0, 500.0, size=3)
        velocity = rng.normal(0.0, 8.0, size=3)
        for step in range(args.points):
            velocity += rng.normal(0.0, 0.4, size=3)  # gentle manoeuvring
            position += velocity
            rows.append(f"{track},{step},{position[0]:.3f},{position[1]:.3f},{position[2]:.3f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(rows) + "\n")
    print(f"wrote {args.tracks} tracks x {args.points} points to {args.output}")


if __name__ == "__main__":
    main()
