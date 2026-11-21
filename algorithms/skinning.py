"""
Skinning of circles by local Hermite arcs.

Implementation of

    R. Kunkli, M. Hoffmann: Skinning of circles and spheres,
    Computer Aided Geometric Design 27 (2010) 611-621,

which is the "envelope" method described in the task sheet.

The construction runs in five steps:

1. check whether the circles form an admissible configuration,
2. localise two contact points on every circle,
3. separate the contact points into a left and a right group,
4. define the tangent vectors at the contact points,
5. join consecutive points of a group by a cubic Hermite arc.

Step 2 is the heart of the method. For an inner circle the two contact
points are given by the two circles of Apollonius of the circle and its
two neighbours. For the first and the last circle they are given by the
common external tangent lines of the first two and the last two circles.
"""

from typing import List, Sequence, Tuple

import numpy as np

from circle_utils import (
    Circle,
    ShapeResult,
    apollonius_contact_points,
    check_admissibility,
    close_tube,
    distance_to_radical_line,
    external_tangent_points,
    hermite_arc,
    normalize,
    perpendicular,
    points_outside_other_disks,
    rotate_minus_90,
)


# Default shape parameter. The paper reports that the value 2 gives the
# most natural shape, and uses it throughout.
DEFAULT_TANGENT_SCALE = 2.0

LEFT = "left"
RIGHT = "right"


# ======================================================================
# Step 2: localisation of the contact points
# ======================================================================


def _travel_direction(
    circles: Sequence[Circle],
    index: int,
) -> np.ndarray:
    """
    Return the direction in which the skin runs past one circle.

    Inner circles use the chord between their two neighbours; the end
    circles use the step towards their single neighbour.
    """

    count = len(circles)

    if count < 2:
        return np.array([1.0, 0.0])

    if index == 0:
        offset = circles[1].center - circles[0].center

    elif index == count - 1:
        offset = circles[-1].center - circles[-2].center

    else:
        offset = circles[index + 1].center - circles[index - 1].center

    try:
        return normalize(offset)

    except ValueError:
        return np.array([1.0, 0.0])


def locate_contact_points(
    circles: Sequence[Circle],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Return the ``(left_point, right_point)`` pair of every circle.

    Inner circles are handled by the Apollonius construction, the first
    and the last circle by common external tangents.

    The separation into the two groups follows directly from the second
    requirement of Definition 2: the tangent of the left skin can be
    rotated clockwise by 90 degrees onto the direction of the center,
    which places the outward normal of a left contact point on the left
    hand side of the direction of travel. The paper derives the same
    split from the position of the radical center; this formulation is
    equivalent and needs no case distinction for the turning direction.
    """

    count = len(circles)

    if count < 2:
        raise ValueError("Skinning needs at least two circles.")

    candidates: List[List[np.ndarray]] = []

    # --------------------------------------------------
    # First circle: common external tangents with the second
    # --------------------------------------------------

    first_pairs = external_tangent_points(circles[0], circles[1])
    candidates.append([pair[0] for pair in first_pairs])

    # --------------------------------------------------
    # Inner circles: circles of Apollonius
    # --------------------------------------------------

    for index in range(1, count - 1):

        points = apollonius_contact_points(
            circles[index - 1],
            circles[index],
            circles[index + 1],
        )

        if len(points) != 2:
            # Last resort, keeps the viewer responsive for broken input.
            tangents = external_tangent_points(
                circles[index - 1],
                circles[index],
            )
            points = [pair[1] for pair in tangents]

        candidates.append(points)

    # --------------------------------------------------
    # Last circle: common external tangents with the one before
    # --------------------------------------------------

    last_pairs = external_tangent_points(circles[-2], circles[-1])
    candidates.append([pair[1] for pair in last_pairs])

    # --------------------------------------------------
    # Separation into the left and the right group
    # --------------------------------------------------

    separated: List[Tuple[np.ndarray, np.ndarray]] = []

    for index, pair in enumerate(candidates):

        direction = _travel_direction(circles, index)
        left_side = perpendicular(direction)

        scored = []

        for point in pair:
            offset = point - circles[index].center
            scored.append((float(np.dot(offset, left_side)), point))

        scored.sort(key=lambda item: item[0])

        # Largest projection onto the left hand side is the left point.
        separated.append((scored[-1][1], scored[0][1]))

    return separated


# ======================================================================
# Step 4: tangent vectors
# ======================================================================


def tangent_direction(
    circle: Circle,
    point: Sequence[float],
    side: str,
) -> np.ndarray:
    """
    Return the unit tangent of the skin at a contact point.

    Definition 2 requires that the tangent of the left skin can be
    rotated clockwise by 90 degrees onto the direction of the center,
    and counterclockwise for the right skin. With the outward normal
    ``n`` this gives ``R(-90) n`` and ``R(+90) n`` respectively.
    """

    normal = normalize(np.asarray(point, dtype=float) - circle.center)

    if side == LEFT:
        return rotate_minus_90(normal)

    if side == RIGHT:
        return perpendicular(normal)

    raise ValueError(f"Unknown skin side: {side}")


def tangent_length(
    point: Sequence[float],
    first: Circle,
    second: Circle,
    scale: float,
) -> float:
    """
    Return the length of a tangent vector for one Hermite arc.

    Unlike Slabaugh's method, which derives the length from the radius
    alone, the length here is the distance of the contact point from
    the radical line of the two circles the arc connects, multiplied by
    a global shape parameter. The radical line carries information
    about both the radii and the distance of the two circles.
    """

    try:
        distance = distance_to_radical_line(point, first, second)

    except ValueError:
        distance = 0.5 * (first.radius + second.radius)

    if distance < 1e-6:
        distance = 0.5 * (first.radius + second.radius)

    return scale * distance


# ======================================================================
# Step 5: the skin itself
# ======================================================================


def _build_side(
    circles: Sequence[Circle],
    contact_points: Sequence[np.ndarray],
    side: str,
    scale: float,
    samples: int,
) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """
    Join the contact points of one group by cubic Hermite arcs.

    Returns the sampled polyline together with the tangent vectors that
    were used, so that the viewer can draw them.
    """

    polyline: List[np.ndarray] = []
    drawn_tangents: List[Tuple[np.ndarray, np.ndarray]] = []

    for index in range(len(circles) - 1):

        start_point = contact_points[index]
        end_point = contact_points[index + 1]

        start_direction = tangent_direction(circles[index], start_point, side)
        end_direction = tangent_direction(circles[index + 1], end_point, side)

        start_length = tangent_length(
            start_point, circles[index], circles[index + 1], scale
        )
        end_length = tangent_length(
            end_point, circles[index], circles[index + 1], scale
        )

        start_tangent = start_direction * start_length
        end_tangent = end_direction * end_length

        arc = hermite_arc(
            start_point,
            end_point,
            start_tangent,
            end_tangent,
            samples=samples,
        )

        # Drop the duplicated joint between consecutive arcs.
        polyline.append(arc if index == 0 else arc[1:])

        drawn_tangents.append((start_point, start_tangent))
        drawn_tangents.append((end_point, end_tangent))

    return np.vstack(polyline), drawn_tangents


def build(
    circles: Sequence[Circle],
    tangent_scale: float = DEFAULT_TANGENT_SCALE,
    samples: int = 48,
    closed: bool = True,
) -> ShapeResult:
    """
    Build the two skins of an ordered sequence of circles.

    Parameters
    ----------
    circles:
        The circles in the order the user placed them.
    tangent_scale:
        Global shape parameter multiplying the tangent lengths. The
        paper recommends 2.
    samples:
        Number of samples per Hermite arc.
    closed:
        Whether to close the two skins into a single tube outline by
        capping the first and the last circle.
    """

    result = ShapeResult(name="Skinning (Hermite)")

    if len(circles) < 2:
        result.warnings.append("place at least two circles")
        return result

    result.warnings.extend(check_admissibility(circles))

    # --------------------------------------------------
    # Contact points
    # --------------------------------------------------

    separated = locate_contact_points(circles)

    left_points = [pair[0] for pair in separated]
    right_points = [pair[1] for pair in separated]

    result.warnings.extend(
        points_outside_other_disks(circles, left_points, "left")
    )
    result.warnings.extend(
        points_outside_other_disks(circles, right_points, "right")
    )

    # --------------------------------------------------
    # The two skins
    # --------------------------------------------------

    left_curve, left_tangents = _build_side(
        circles, left_points, LEFT, tangent_scale, samples
    )
    right_curve, right_tangents = _build_side(
        circles, right_points, RIGHT, tangent_scale, samples
    )

    result.curves.append(("boundary", left_curve))
    result.curves.append(("boundary", right_curve))

    result.points.append(("contact", np.vstack(left_points)))
    result.points.append(("contact", np.vstack(right_points)))

    result.tangents.extend(left_tangents)
    result.tangents.extend(right_tangents)

    # --------------------------------------------------
    # Closing the tube
    # --------------------------------------------------

    if closed:

        result.outline, start_cap, end_cap = close_tube(
            left_curve,
            right_curve,
            circles[0],
            circles[-1],
            start_outward=-_travel_direction(circles, 0),
            end_outward=_travel_direction(circles, len(circles) - 1),
            samples=max(8, samples // 2),
        )

        result.curves.append(("boundary", start_cap))
        result.curves.append(("boundary", end_cap))

    result.info["Contacts"] = f"{2 * len(circles)}"
    result.info["Arcs"] = f"{2 * (len(circles) - 1)}"
    result.info["Shape par."] = f"{tangent_scale:.2f}"

    return result
