"""
Example circle configurations.

These play the same role as the STL models of Task 1: they give the
viewer something meaningful to show before the user starts clicking,
and they make the behaviour of the two methods easy to compare.

All coordinates are in world units; the viewer fits them to the window.
"""

from typing import Dict, List

import numpy as np

from circle_utils import Circle


def _chain(points) -> List[Circle]:
    return [Circle(float(x), float(y), float(r)) for x, y, r in points]


def snake() -> List[Circle]:
    """A gently waving chain of slowly shrinking circles."""

    circles = []

    for index in range(7):
        t = index / 6.0
        x = -285.0 + 95.0 * index
        y = 60.0 * np.sin(1.6 * t * np.pi)
        radius = 58.0 - 20.0 * t

        circles.append(Circle(x, float(y), radius))

    return circles


def bulb() -> List[Circle]:
    """A narrow neck opening into a wide head."""

    return _chain(
        [
            (-280.0, 0.0, 26.0),
            (-170.0, 10.0, 30.0),
            (-60.0, 0.0, 38.0),
            (60.0, -10.0, 62.0),
            (190.0, 0.0, 92.0),
            (300.0, 10.0, 60.0),
        ]
    )


def spiral() -> List[Circle]:
    """
    Circles on an opening spiral, a harder but still admissible case.

    The sweep deliberately stays below a full turn: Definition 1
    forbids closed loops of four or more circles, so a spiral that
    bites its own tail would no longer be an admissible configuration.

    Each radius is derived from the distance to the next center, which
    keeps consecutive circles slightly overlapping all the way out.
    """

    count = 6
    angles = np.linspace(0.0, np.radians(225.0), count)
    distances = 95.0 + 32.0 * np.arange(count)

    centers = np.column_stack(
        (distances * np.cos(angles), distances * np.sin(angles))
    )

    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    gaps = np.concatenate(([steps[0]], steps))

    return [
        Circle(float(center[0]), float(center[1]), float(0.56 * gap))
        for center, gap in zip(centers, gaps)
    ]


def equal_chain() -> List[Circle]:
    """Equal circles with collinear centers: the degenerate case."""

    return _chain(
        [(-280.0 + 140.0 * index, 0.0, 55.0) for index in range(5)]
    )


def arch() -> List[Circle]:
    """The simplest non trivial case, three circles forming an arch."""

    return _chain(
        [
            (-220.0, -40.0, 60.0),
            (0.0, 70.0, 45.0),
            (220.0, -40.0, 60.0),
        ]
    )


PRESETS: Dict[str, callable] = {
    "Snake": snake,
    "Bulb": bulb,
    "Arch": arch,
    "Equal chain": equal_chain,
    "Spiral": spiral,
}

DEFAULT_PRESET = "Snake"


def load(name: str) -> List[Circle]:
    """Return a fresh copy of a named preset."""

    if name not in PRESETS:
        raise KeyError(f"Unknown preset: {name}")

    return PRESETS[name]()
