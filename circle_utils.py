"""
Shared geometry for shape modelling with circles.

This module holds everything that is independent of the chosen
construction method:

- the :class:`Circle` value type,
- elementary planar helpers (perpendicular, normalisation, ...),
- radical lines and radical centers,
- common external tangents of two circles,
- the two Apollonius circles of three circles, and the contact
  points they define,
- the admissibility test of Definition 1 in Kunkli & Hoffmann (2010),
- the :class:`ShapeResult` container returned by every algorithm.

References
----------
R. Kunkli, M. Hoffmann: Skinning of circles and spheres,
Computer Aided Geometric Design 27 (2010) 611-621.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np


# Tolerance used for all degeneracy tests.
EPSILON = 1e-9


# ======================================================================
# Value types
# ======================================================================


@dataclass(frozen=True)
class Circle:
    """An oriented circle in the plane, given by its center and radius."""

    x: float
    y: float
    radius: float

    @property
    def center(self) -> np.ndarray:
        """Return the center as a float array of shape (2,)."""
        return np.array([self.x, self.y], dtype=float)

    def point_at(self, angle: float) -> np.ndarray:
        """Return the boundary point at the given angle in radians."""
        return self.center + self.radius * np.array(
            [np.cos(angle), np.sin(angle)],
            dtype=float,
        )

    def angle_of(self, point: Sequence[float]) -> float:
        """Return the polar angle of a point measured from the center."""
        offset = np.asarray(point, dtype=float) - self.center
        return float(np.arctan2(offset[1], offset[0]))

    def contains(self, point: Sequence[float], tolerance: float = 1e-7) -> bool:
        """Return True when the point lies inside the closed disk."""
        offset = np.asarray(point, dtype=float) - self.center
        return bool(np.hypot(offset[0], offset[1]) < self.radius - tolerance)

    def moved_to(self, x: float, y: float) -> "Circle":
        """Return a copy of this circle placed at a new center."""
        return Circle(float(x), float(y), self.radius)

    def resized_to(self, radius: float) -> "Circle":
        """Return a copy of this circle with a new radius."""
        return Circle(self.x, self.y, float(radius))


@dataclass
class ShapeResult:
    """
    Uniform output of every construction method.

    The viewer renders any algorithm through this container, so a new
    method only has to fill in the fields it actually produces.

    Attributes
    ----------
    name:
        Human readable name of the method.
    outline:
        Closed polygon of the generated tube, or ``None``. Used for the
        translucent fill.
    curves:
        ``(role, polyline)`` pairs. The role selects the pen used by the
        viewer: ``"boundary"``, ``"center"`` or ``"helper"``.
    points:
        ``(role, array_of_points)`` pairs, for example the contact
        points of the skin.
    tangents:
        ``(origin, vector)`` pairs drawn as arrows.
    warnings:
        Human readable problems found in the input configuration.
    info:
        Short ``label -> value`` strings shown in the statistics panel.
    """

    name: str
    outline: Optional[np.ndarray] = None
    curves: List[Tuple[str, np.ndarray]] = field(default_factory=list)
    points: List[Tuple[str, np.ndarray]] = field(default_factory=list)
    tangents: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)


# ======================================================================
# Elementary planar helpers
# ======================================================================


def perpendicular(vector: Sequence[float]) -> np.ndarray:
    """Rotate a planar vector by +90 degrees (counterclockwise)."""
    vector = np.asarray(vector, dtype=float)
    return np.array([-vector[1], vector[0]], dtype=float)


def rotate_minus_90(vector: Sequence[float]) -> np.ndarray:
    """Rotate a planar vector by -90 degrees (clockwise)."""
    vector = np.asarray(vector, dtype=float)
    return np.array([vector[1], -vector[0]], dtype=float)


def normalize(vector: Sequence[float]) -> np.ndarray:
    """Return a unit vector; raises for a vector of zero length."""
    vector = np.asarray(vector, dtype=float)
    length = float(np.hypot(vector[0], vector[1]))

    if length < EPSILON:
        raise ValueError("Cannot normalize a zero length vector.")

    return vector / length


# ======================================================================
# Radical line and radical center
# ======================================================================


def radical_line(first: Circle, second: Circle) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return the radical line of two circles as ``(point, unit_normal)``.

    The radical line is the locus of points from which the tangents
    drawn to both circles have equal length. It is orthogonal to the
    line of centers, so it is enough to compute its distance from the
    first center.
    """

    offset = second.center - first.center
    distance = float(np.hypot(offset[0], offset[1]))

    if distance < EPSILON:
        raise ValueError("Concentric circles have no radical line.")

    direction = offset / distance

    # Signed distance of the radical line from the first center.
    shift = 0.5 * (
        distance + (first.radius ** 2 - second.radius ** 2) / distance
    )

    return first.center + shift * direction, direction


def distance_to_radical_line(
    point: Sequence[float],
    first: Circle,
    second: Circle,
) -> float:
    """Return the unsigned distance of a point from a radical line."""

    anchor, normal = radical_line(first, second)
    offset = np.asarray(point, dtype=float) - anchor

    return abs(float(np.dot(offset, normal)))


def radical_center(
    first: Circle,
    second: Circle,
    third: Circle,
) -> Optional[np.ndarray]:
    """
    Return the radical center of three circles.

    By a classical theorem of Monge the three radical lines either meet
    in a single point or are parallel. ``None`` is returned in the
    parallel case, which happens exactly for collinear centers.
    """

    def power_coefficients(circle: Circle) -> Tuple[float, float, float]:
        return (
            circle.x,
            circle.y,
            circle.x ** 2 + circle.y ** 2 - circle.radius ** 2,
        )

    x1, y1, k1 = power_coefficients(first)
    x2, y2, k2 = power_coefficients(second)
    x3, y3, k3 = power_coefficients(third)

    matrix = 2.0 * np.array(
        [[x1 - x2, y1 - y2], [x2 - x3, y2 - y3]],
        dtype=float,
    )

    rhs = np.array([k1 - k2, k2 - k3], dtype=float)

    determinant = float(np.linalg.det(matrix))

    if abs(determinant) < EPSILON:
        return None

    return np.linalg.solve(matrix, rhs)


# ======================================================================
# Common external tangents
# ======================================================================


def external_tangent_points(
    first: Circle,
    second: Circle,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Return the contact points of the two common external tangent lines.

    Each entry is the pair ``(point_on_first, point_on_second)``.

    A line with unit normal ``n`` is tangent to both circles on the same
    side when ``n . (c1 - c2) = r1 - r2``. Writing ``n`` in the frame of
    the center direction gives the two solutions below. The contact
    point is the foot of the perpendicular dropped from the center onto
    the line, which is ``c_i - r_i n`` for this orientation of ``n``.
    """

    offset = second.center - first.center
    distance = float(np.hypot(offset[0], offset[1]))

    if distance < EPSILON:
        raise ValueError("Concentric circles have no external tangent.")

    direction = offset / distance
    normal_direction = perpendicular(direction)

    along = (second.radius - first.radius) / distance

    if abs(along) > 1.0 + 1e-12:
        raise ValueError(
            "One circle lies strictly inside the other; "
            "there is no common external tangent."
        )

    across = float(np.sqrt(max(0.0, 1.0 - along ** 2)))

    results = []

    for sign in (+1.0, -1.0):

        normal = along * direction + sign * across * normal_direction

        results.append(
            (
                first.center - first.radius * normal,
                second.center - second.radius * normal,
            )
        )

    return results


# ======================================================================
# The problem of Apollonius
# ======================================================================


def apollonius_circles(
    first: Circle,
    second: Circle,
    third: Circle,
) -> List[Tuple[np.ndarray, float]]:
    """
    Return the circles touching all three given circles with matching
    orientation, as ``(center, signed_radius)`` pairs.

    The three circles are read as oriented circles carrying the same
    orientation. Two oriented circles ``(c, p)`` and ``(c_i, r_i)``
    touch with matching orientation exactly when

        |c - c_i| = |p - r_i| .

    Squaring and introducing ``S = |c|^2 - p^2`` turns this into

        2 x_i x + 2 y_i y - 2 r_i p - S = x_i^2 + y_i^2 - r_i^2 ,

    which is linear in ``(x, y, p, S)``. Subtracting the equations of
    two pairs of circles removes ``S`` and leaves two linear equations,
    so the center becomes an affine function of the signed radius.
    Substituting back into one quadratic equation yields a quadratic in
    the signed radius whose two roots are the two solutions.

    An empty list is returned for the degenerate configurations in
    which the construction collapses, most notably collinear centers.
    """

    circles = (first, second, third)

    centers = np.array([circle.center for circle in circles], dtype=float)
    radii = np.array([circle.radius for circle in circles], dtype=float)

    powers = np.sum(centers ** 2, axis=1) - radii ** 2

    # --------------------------------------------------
    # 1. Center as an affine function of the signed radius
    # --------------------------------------------------

    matrix = 2.0 * np.array(
        [centers[0] - centers[1], centers[1] - centers[2]],
        dtype=float,
    )

    if abs(float(np.linalg.det(matrix))) < 1e-12:
        # Collinear centers: the radical lines are parallel and the
        # construction has to be replaced by common tangent lines.
        return []

    rhs = np.array([powers[0] - powers[1], powers[1] - powers[2]], dtype=float)
    slope_rhs = 2.0 * np.array([radii[0] - radii[1], radii[1] - radii[2]])

    base = np.linalg.solve(matrix, rhs)
    slope = np.linalg.solve(matrix, slope_rhs)

    # --------------------------------------------------
    # 2. Quadratic equation for the signed radius
    # --------------------------------------------------

    offset = base - centers[0]

    quadratic = float(np.dot(slope, slope)) - 1.0
    linear = 2.0 * (float(np.dot(offset, slope)) + radii[0])
    constant = float(np.dot(offset, offset)) - radii[0] ** 2

    solutions: List[float] = []

    if abs(quadratic) < 1e-12:
        # One solution escaped to infinity: it degenerated into a line.
        if abs(linear) < 1e-12:
            return []

        solutions.append(-constant / linear)

    else:
        discriminant = linear ** 2 - 4.0 * quadratic * constant

        if discriminant < -1e-9:
            return []

        root = float(np.sqrt(max(0.0, discriminant)))

        solutions.append((-linear + root) / (2.0 * quadratic))
        solutions.append((-linear - root) / (2.0 * quadratic))

    return [
        (base + slope * signed_radius, float(signed_radius))
        for signed_radius in solutions
    ]


def contact_point_with(
    circle: Circle,
    solution_center: Sequence[float],
    solution_radius: float,
) -> Optional[np.ndarray]:
    """
    Return the point where a solution circle touches the given circle.

    With signed radii the contact point of two oriented circles that
    touch with matching orientation is

        p = c_i + r_i * (c - c_i) / (r_i - p) ,

    which covers internal and external contact in a single formula.
    """

    denominator = circle.radius - solution_radius

    if abs(denominator) < EPSILON:
        return None

    offset = np.asarray(solution_center, dtype=float) - circle.center

    return circle.center + circle.radius * offset / denominator


def apollonius_contact_points(
    previous: Circle,
    current: Circle,
    following: Circle,
) -> List[np.ndarray]:
    """
    Return the two contact points that the Apollonius circles of three
    consecutive circles define on the middle circle.

    Falls back to the common external tangents of the neighbouring pair
    when the Apollonius construction degenerates, which is exactly the
    special case of collinear centers mentioned in the paper.
    """

    points: List[np.ndarray] = []

    for solution_center, solution_radius in apollonius_circles(
        previous, current, following
    ):
        point = contact_point_with(current, solution_center, solution_radius)

        if point is not None:
            points.append(point)

    if len(points) == 2:
        return points

    # --------------------------------------------------
    # Degenerate fallback: common external tangents
    # --------------------------------------------------

    try:
        tangents = external_tangent_points(previous, following)

    except ValueError:
        tangents = external_tangent_points(previous, current)

        return [pair[1] for pair in tangents]

    # Project the tangent normals onto the middle circle.
    fallback = []

    for point_on_previous, _ in tangents:

        try:
            normal = normalize(point_on_previous - previous.center)

        except ValueError:  # pragma: no cover - defensive
            continue

        fallback.append(current.center + current.radius * normal)

    return fallback


# ======================================================================
# Admissible configuration (Definition 1)
# ======================================================================


def _disks_intersect(first: Circle, second: Circle) -> bool:
    """Return True when the two closed disks share at least one point."""
    offset = second.center - first.center
    distance = float(np.hypot(offset[0], offset[1]))

    return distance <= first.radius + second.radius


def _circle_covered_by_others(
    index: int,
    circles: Sequence[Circle],
    samples: int = 180,
) -> bool:
    """
    Return True when the whole boundary of one circle is swallowed by
    the union of the remaining disks.

    This is the practical test of the first condition of Definition 1:
    a circle may not disappear inside the union of the other circles.
    """

    circle = circles[index]
    others = [other for position, other in enumerate(circles) if position != index]

    if not others:
        return False

    angles = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)

    boundary = circle.center + circle.radius * np.column_stack(
        (np.cos(angles), np.sin(angles))
    )

    covered = np.zeros(samples, dtype=bool)

    for other in others:
        distances = np.linalg.norm(boundary - other.center, axis=1)
        covered |= distances < other.radius

    return bool(np.all(covered))


def check_admissibility(circles: Sequence[Circle]) -> List[str]:
    """
    Check Definition 1 of Kunkli & Hoffmann and report every violation.

    The conditions are:

    1. no circle lies inside the union of the other circles,
    2. two disks may only intersect when their indices differ by at
       most two,
    3. the radical center of three consecutive circles must lie outside
       all three of them.

    The result is a list of human readable messages, empty when the
    configuration is admissible. The messages are warnings rather than
    errors: the viewer still draws a shape so that the effect of a bad
    configuration stays visible.
    """

    messages: List[str] = []
    count = len(circles)

    if count < 2:
        return messages

    # --------------------------------------------------
    # 1. No circle inside the union of the others
    # --------------------------------------------------

    for index in range(count):
        if _circle_covered_by_others(index, circles):
            messages.append(
                f"circle {index + 1} is swallowed by the other circles"
            )

    # --------------------------------------------------
    # 2. Only near neighbours may overlap
    # --------------------------------------------------

    for i in range(count):
        for j in range(i + 3, count):
            if _disks_intersect(circles[i], circles[j]):
                messages.append(
                    f"circles {i + 1} and {j + 1} overlap but are not neighbours"
                )

    # --------------------------------------------------
    # 3. Radical center outside the three circles
    # --------------------------------------------------

    for index in range(1, count - 1):

        center = radical_center(
            circles[index - 1],
            circles[index],
            circles[index + 1],
        )

        if center is None:
            # Collinear centers are handled by the tangent fallback.
            continue

        triple = (circles[index - 1], circles[index], circles[index + 1])

        if any(circle.contains(center) for circle in triple):
            messages.append(
                f"radical center of circles {index}-{index + 2} "
                "falls inside one of them"
            )

    return messages


def points_outside_other_disks(
    circles: Sequence[Circle],
    points: Sequence[np.ndarray],
    label: str,
) -> List[str]:
    """
    Check the last requirement of Definition 2.

    Every contact point has to lie outside all circles other than its
    own one.
    """

    messages: List[str] = []

    for index, point in enumerate(points):

        if point is None:
            continue

        for other_index, circle in enumerate(circles):

            if other_index == index:
                continue

            if circle.contains(point):
                messages.append(
                    f"{label} contact point on circle {index + 1} "
                    f"lies inside circle {other_index + 1}"
                )
                break

    return messages


# ======================================================================
# Curve primitives
# ======================================================================


def hermite_arc(
    start_point: Sequence[float],
    end_point: Sequence[float],
    start_tangent: Sequence[float],
    end_tangent: Sequence[float],
    samples: int = 48,
) -> np.ndarray:
    """
    Sample the cubic Hermite arc defined by two points and two tangents.

    q(t) = H03(t) q(0) + H13(t) q(1) + H23(t) q'(0) + H33(t) q'(1)

    with

    H03 = 2t^3 - 3t^2 + 1,   H13 = -2t^3 + 3t^2,
    H23 =  t^3 - 2t^2 + t,   H33 =   t^3 -  t^2 .
    """

    if samples < 2:
        raise ValueError("A Hermite arc needs at least two samples.")

    t = np.linspace(0.0, 1.0, samples).reshape(-1, 1)

    h03 = 2.0 * t ** 3 - 3.0 * t ** 2 + 1.0
    h13 = -2.0 * t ** 3 + 3.0 * t ** 2
    h23 = t ** 3 - 2.0 * t ** 2 + t
    h33 = t ** 3 - t ** 2

    start_point = np.asarray(start_point, dtype=float)
    end_point = np.asarray(end_point, dtype=float)
    start_tangent = np.asarray(start_tangent, dtype=float)
    end_tangent = np.asarray(end_tangent, dtype=float)

    return (
        h03 * start_point
        + h13 * end_point
        + h23 * start_tangent
        + h33 * end_tangent
    )


def circular_arc(
    circle: Circle,
    start_angle: float,
    end_angle: float,
    through_angle: float,
    samples: int = 32,
) -> np.ndarray:
    """
    Sample the arc of a circle running from one angle to another.

    Of the two possible sweeps the one passing through
    ``through_angle`` is chosen, which is how the end caps of the tube
    are forced onto the outer side of the shape.
    """

    def wrap(value: float) -> float:
        """Map an angle difference into [0, 2 pi)."""
        return float(np.mod(value, 2.0 * np.pi))

    forward = wrap(end_angle - start_angle)
    to_through = wrap(through_angle - start_angle)

    if to_through <= forward:
        sweep = forward
    else:
        sweep = forward - 2.0 * np.pi

    t = np.linspace(0.0, 1.0, samples)
    angles = start_angle + sweep * t

    return circle.center + circle.radius * np.column_stack(
        (np.cos(angles), np.sin(angles))
    )


def _end_cap_arc(
    circle: Circle,
    start_point: Sequence[float],
    end_point: Sequence[float],
    outward: Sequence[float],
    samples: int,
) -> np.ndarray:
    """
    Return the arc that closes a tube over one of its end circles.

    The sweep is forced through the point of the circle lying furthest
    in the outward direction, so the cap bulges away from the chain
    instead of cutting across it.
    """

    through = circle.center + circle.radius * np.asarray(outward, dtype=float)

    return circular_arc(
        circle,
        circle.angle_of(start_point),
        circle.angle_of(end_point),
        circle.angle_of(through),
        samples=samples,
    )


def close_tube(
    upper: np.ndarray,
    lower: np.ndarray,
    first: Circle,
    last: Circle,
    start_outward: Sequence[float],
    end_outward: Sequence[float],
    samples: int = 24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Join the two boundary curves of a tube into a single closed loop.

    Both curves are expected to run in the same direction, from the
    first circle to the last one. The loop follows the upper curve
    forwards, sweeps around the last circle, follows the lower curve
    backwards and sweeps around the first circle.

    Every construction method ends this way, so the step lives here
    rather than in each of them.

    Returns
    -------
    ``(outline, start_cap, end_cap)``. The two caps are returned
    separately so that a caller can also stroke them as curves.
    """

    end_cap = _end_cap_arc(last, upper[-1], lower[-1], end_outward, samples)
    start_cap = _end_cap_arc(first, lower[0], upper[0], start_outward, samples)

    outline = np.vstack(
        [
            upper,
            end_cap[1:],
            lower[::-1][1:],
            start_cap[1:],
        ]
    )

    return outline, start_cap, end_cap


def de_casteljau(control: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """
    Evaluate a Bezier curve of arbitrary dimension with de Casteljau's
    algorithm, which is numerically stable even for high degrees.

    Parameters
    ----------
    control:
        Control values of shape ``(degree + 1,)`` or ``(degree + 1, d)``.
    parameters:
        Parameter values in ``[0, 1]``.

    Returns
    -------
    Array of shape ``(len(parameters),)`` or ``(len(parameters), d)``.
    """

    control = np.asarray(control, dtype=float)
    parameters = np.asarray(parameters, dtype=float).reshape(-1)

    scalar_input = control.ndim == 1

    if scalar_input:
        control = control.reshape(-1, 1)

    if control.shape[0] == 0:
        raise ValueError("A Bezier curve needs at least one control value.")

    # Shape: (degree + 1, len(parameters), dimension)
    stage = np.repeat(control[:, None, :], parameters.size, axis=1)

    weights = parameters.reshape(1, -1, 1)

    while stage.shape[0] > 1:
        stage = (1.0 - weights) * stage[:-1] + weights * stage[1:]

    result = stage[0]

    return result[:, 0] if scalar_input else result


def bezier_derivative_control(control: np.ndarray) -> np.ndarray:
    """
    Return the control values of the derivative of a Bezier curve.

    The derivative of a degree ``n`` curve is the degree ``n - 1`` curve
    built from ``n * (b[k + 1] - b[k])``.
    """

    control = np.asarray(control, dtype=float)
    degree = control.shape[0] - 1

    if degree < 1:
        return np.zeros_like(control[:1])

    return degree * (control[1:] - control[:-1])
