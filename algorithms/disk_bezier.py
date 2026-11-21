"""
Disk Bezier curves.

Implementation of

    Q. Lin, J.G. Rokne: Disk Bezier curves,
    Computer Aided Geometric Design 15 (1998) 721-737,

which is the second method offered by the task sheet.

Here the placed circles act as control disks. Writing a control disk as
``(c_k ; r_k)`` and using disk arithmetic, the disk Bezier curve

    <Q>(t) = sum_k <P_k> B_k^n(t)

splits into two ordinary Bezier curves:

- a center curve ``c(t)`` with the circle centers as control points,
- a scalar radius function ``r(t)`` with the radii as control values.

The visible tube is the boundary of the swept disk, that is the
envelope of the one parameter family of circles ``(c(t); r(t))``.
"""

from typing import Sequence

import numpy as np

from circle_utils import (
    Circle,
    ShapeResult,
    bezier_derivative_control,
    close_tube,
    de_casteljau,
    normalize,
)


DEFAULT_SAMPLES = 400


# ======================================================================
# The envelope
# ======================================================================


def envelope(
    center_control: np.ndarray,
    radius_control: np.ndarray,
    parameters: np.ndarray,
):
    """
    Return the two envelope branches of a disk Bezier curve.

    A point of the envelope satisfies both

        |p - c(t)|^2 = r(t)^2            (the point is on the circle)
        c'(t) . (p - c(t)) = -r(t) r'(t) (the circle is tangent there)

    Writing ``p - c`` in the frame of the unit tangent ``T = c'/|c'|``
    and its normal ``N`` turns this into

        p = c + (r / |c'|^2) * ( -r' c'  +/-  sqrt(|c'|^2 - r'^2) * N' )

    with ``N' = perpendicular(c')``. Real solutions require
    ``|c'| > |r'|``: where the radius grows faster than the center
    moves, the family of disks has no envelope.

    Returns
    -------
    ``(centers, radii, upper, lower, valid)`` where ``valid`` marks the
    parameters at which the envelope exists.
    """

    centers = de_casteljau(center_control, parameters)
    radii = de_casteljau(radius_control, parameters)

    center_derivative = de_casteljau(
        bezier_derivative_control(center_control), parameters
    )
    radius_derivative = de_casteljau(
        bezier_derivative_control(radius_control), parameters
    )

    speed_squared = np.sum(center_derivative ** 2, axis=1)

    # Guard against a stationary center curve.
    safe_speed = np.where(speed_squared > 1e-18, speed_squared, 1.0)

    inner = speed_squared - radius_derivative ** 2
    valid = (inner > 0.0) & (speed_squared > 1e-18)

    root = np.sqrt(np.clip(inner, 0.0, None))

    # perpendicular(c') rotated by +90 degrees
    normal_derivative = np.column_stack(
        (-center_derivative[:, 1], center_derivative[:, 0])
    )

    scale = (radii / safe_speed).reshape(-1, 1)

    along = (-radius_derivative).reshape(-1, 1) * center_derivative
    across = root.reshape(-1, 1) * normal_derivative

    upper = centers + scale * (along + across)
    lower = centers + scale * (along - across)

    return centers, radii, upper, lower, valid


# ======================================================================
# Public entry point
# ======================================================================


def build(
    circles: Sequence[Circle],
    samples: int = DEFAULT_SAMPLES,
    closed: bool = True,
    show_center_curve: bool = True,
) -> ShapeResult:
    """
    Build the disk Bezier curve of an ordered sequence of control disks.

    Parameters
    ----------
    circles:
        The control disks in the order the user placed them.
    samples:
        Number of samples along the curve.
    closed:
        Whether to cap the first and the last control disk so that the
        tube becomes a single closed region.
    show_center_curve:
        Whether to emit the center Bezier curve as a helper curve.
    """

    result = ShapeResult(name="Disk Bezier")

    if len(circles) < 2:
        result.warnings.append("place at least two circles")
        return result

    center_control = np.array([circle.center for circle in circles], dtype=float)
    radius_control = np.array([circle.radius for circle in circles], dtype=float)

    parameters = np.linspace(0.0, 1.0, samples)

    centers, radii, upper, lower, valid = envelope(
        center_control, radius_control, parameters
    )

    if not np.any(valid):
        result.warnings.append(
            "the envelope does not exist: the radius changes faster "
            "than the center moves everywhere along the curve"
        )
        if show_center_curve:
            result.curves.append(("center", centers))
        return result

    if not np.all(valid):
        missing = int(np.count_nonzero(~valid))
        result.warnings.append(
            f"the envelope is undefined at {missing} of {samples} samples "
            "(radius grows faster than the center moves)"
        )

    upper_valid = upper[valid]
    lower_valid = lower[valid]

    result.curves.append(("boundary", upper_valid))
    result.curves.append(("boundary", lower_valid))

    if show_center_curve:
        result.curves.append(("center", centers))

    # --------------------------------------------------
    # Control polygon of the centers
    # --------------------------------------------------

    result.curves.append(("helper", center_control))
    result.points.append(("control", center_control))

    # --------------------------------------------------
    # Closing the tube over the first and the last disk
    # --------------------------------------------------

    # With gaps in the envelope a single closed region is not
    # meaningful, so the outline is left out and only the two branches
    # are drawn.
    if closed and np.all(valid):

        try:
            start_outward = -normalize(circles[1].center - circles[0].center)
            end_outward = normalize(circles[-1].center - circles[-2].center)

        except ValueError:
            start_outward = np.array([-1.0, 0.0])
            end_outward = np.array([1.0, 0.0])

        result.outline, _, _ = close_tube(
            upper_valid,
            lower_valid,
            circles[0],
            circles[-1],
            start_outward=start_outward,
            end_outward=end_outward,
            samples=max(8, samples // 16),
        )

    result.info["Degree"] = f"{len(circles) - 1}"
    result.info["Samples"] = f"{samples}"
    result.info["Radius"] = f"{radii.min():.1f} .. {radii.max():.1f}"

    return result
