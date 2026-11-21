"""
Tests for the disk Bezier curves of Lin and Rokne.

The envelope is checked against the two equations that define it:

    |p - c(t)|^2 = r(t)^2 ,
    c'(t) . (p - c(t)) = -r(t) r'(t) .
"""

import numpy as np
import pytest

from algorithms import disk_bezier
from circle_utils import (
    Circle,
    bezier_derivative_control,
    de_casteljau,
)


def control_disks():
    return [
        Circle(-120.0, 0.0, 22.0),
        Circle(-40.0, 60.0, 34.0),
        Circle(50.0, -20.0, 28.0),
        Circle(130.0, 30.0, 18.0),
    ]


def _controls(circles):
    centers = np.array([circle.center for circle in circles])
    radii = np.array([circle.radius for circle in circles])
    return centers, radii


# ======================================================================
# Center curve and radius function
# ======================================================================


def test_the_center_curve_is_the_bezier_curve_of_the_centers():
    circles = control_disks()
    centers, radii = _controls(circles)

    parameters = np.linspace(0.0, 1.0, 17)

    evaluated, _, _, _, _ = disk_bezier.envelope(centers, radii, parameters)

    assert np.allclose(evaluated, de_casteljau(centers, parameters))


def test_the_curve_starts_and_ends_at_the_outer_control_disks():
    circles = control_disks()
    centers, radii = _controls(circles)

    evaluated, sampled_radii, _, _, _ = disk_bezier.envelope(
        centers, radii, np.array([0.0, 1.0])
    )

    assert np.allclose(evaluated[0], circles[0].center)
    assert np.allclose(evaluated[-1], circles[-1].center)

    assert sampled_radii[0] == pytest.approx(circles[0].radius)
    assert sampled_radii[-1] == pytest.approx(circles[-1].radius)


def test_the_radius_stays_within_the_range_of_the_control_radii():
    """A consequence of the convex hull property of Bernstein bases."""

    circles = control_disks()
    centers, radii = _controls(circles)

    _, sampled_radii, _, _, _ = disk_bezier.envelope(
        centers, radii, np.linspace(0.0, 1.0, 201)
    )

    assert sampled_radii.min() >= radii.min() - 1e-9
    assert sampled_radii.max() <= radii.max() + 1e-9


# ======================================================================
# The envelope
# ======================================================================


def test_envelope_points_lie_on_the_moving_circle():
    circles = control_disks()
    centers, radii = _controls(circles)

    parameters = np.linspace(0.0, 1.0, 97)

    sampled_centers, sampled_radii, upper, lower, valid = (
        disk_bezier.envelope(centers, radii, parameters)
    )

    assert np.all(valid)

    for branch in (upper, lower):
        distances = np.linalg.norm(branch - sampled_centers, axis=1)
        assert np.allclose(distances, sampled_radii)


def test_envelope_satisfies_the_tangency_equation():
    circles = control_disks()
    centers, radii = _controls(circles)

    parameters = np.linspace(0.05, 0.95, 41)

    sampled_centers, sampled_radii, upper, lower, _ = disk_bezier.envelope(
        centers, radii, parameters
    )

    center_derivative = de_casteljau(
        bezier_derivative_control(centers), parameters
    )
    radius_derivative = de_casteljau(
        bezier_derivative_control(radii), parameters
    )

    for branch in (upper, lower):

        left_hand = np.sum(
            center_derivative * (branch - sampled_centers), axis=1
        )
        right_hand = -sampled_radii * radius_derivative

        assert np.allclose(left_hand, right_hand, atol=1e-7)


def test_constant_radii_produce_offset_curves():
    """
    With equal radii the envelope reduces to the two offsets of the
    center curve at the common radius.
    """

    radius = 25.0

    circles = [
        Circle(-100.0, 0.0, radius),
        Circle(-10.0, 70.0, radius),
        Circle(90.0, -10.0, radius),
    ]

    centers, radii = _controls(circles)
    parameters = np.linspace(0.0, 1.0, 51)

    sampled_centers, _, upper, lower, valid = disk_bezier.envelope(
        centers, radii, parameters
    )

    assert np.all(valid)

    center_derivative = de_casteljau(
        bezier_derivative_control(centers), parameters
    )

    normals = np.column_stack(
        (-center_derivative[:, 1], center_derivative[:, 0])
    )
    normals /= np.linalg.norm(normals, axis=1).reshape(-1, 1)

    assert np.allclose(upper, sampled_centers + radius * normals)
    assert np.allclose(lower, sampled_centers - radius * normals)


def test_the_envelope_is_reported_as_missing_when_it_cannot_exist():
    """
    Real solutions need ||c'|| > |r'|. A radius that explodes while the
    center barely moves breaks that condition.
    """

    circles = [
        Circle(0.0, 0.0, 5.0),
        Circle(2.0, 0.0, 400.0),
        Circle(4.0, 0.0, 5.0),
    ]

    result = disk_bezier.build(circles, samples=120)

    assert any("envelope" in message for message in result.warnings)


# ======================================================================
# The result container
# ======================================================================


def test_build_returns_two_boundaries_and_a_center_curve():
    result = disk_bezier.build(control_disks(), samples=160)

    roles = [role for role, _ in result.curves]

    assert roles.count("boundary") == 2
    assert "center" in roles

    assert result.outline is not None
    assert result.warnings == []


def test_degree_is_reported_correctly():
    circles = control_disks()

    result = disk_bezier.build(circles)

    assert result.info["Degree"] == str(len(circles) - 1)


def test_the_input_circles_are_never_modified():
    circles = control_disks()
    snapshot = [(c.x, c.y, c.radius) for c in circles]

    disk_bezier.build(circles)

    assert [(c.x, c.y, c.radius) for c in circles] == snapshot


def test_a_single_circle_is_reported_instead_of_crashing():
    result = disk_bezier.build([Circle(0.0, 0.0, 10.0)])

    assert result.outline is None
    assert result.warnings
