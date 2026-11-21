"""Tests for the shared geometry helpers."""

import math

import numpy as np
import pytest

from circle_utils import (
    Circle,
    apollonius_circles,
    apollonius_contact_points,
    bezier_derivative_control,
    check_admissibility,
    circular_arc,
    contact_point_with,
    de_casteljau,
    external_tangent_points,
    hermite_arc,
    normalize,
    perpendicular,
    radical_center,
    radical_line,
    rotate_minus_90,
)


# ======================================================================
# Elementary helpers
# ======================================================================


def test_rotations_are_inverse_of_each_other():
    vector = np.array([3.0, -7.0])

    assert np.allclose(perpendicular(rotate_minus_90(vector)), vector)
    assert np.allclose(rotate_minus_90(perpendicular(vector)), vector)


def test_perpendicular_turns_counterclockwise():
    assert np.allclose(perpendicular([1.0, 0.0]), [0.0, 1.0])


def test_normalize_rejects_the_zero_vector():
    with pytest.raises(ValueError):
        normalize([0.0, 0.0])


# ======================================================================
# Radical line and radical center
# ======================================================================


def test_radical_line_of_equal_circles_is_the_bisector():
    first = Circle(-5.0, 0.0, 2.0)
    second = Circle(5.0, 0.0, 2.0)

    anchor, normal = radical_line(first, second)

    assert np.allclose(anchor, [0.0, 0.0])
    assert np.allclose(normal, [1.0, 0.0])


def test_radical_line_has_equal_tangent_lengths():
    first = Circle(0.0, 0.0, 3.0)
    second = Circle(10.0, 2.0, 5.0)

    anchor, normal = radical_line(first, second)

    # Any point of the radical line has equal power to both circles.
    along = perpendicular(normal)

    for step in (-4.0, 0.0, 7.5):

        point = anchor + step * along

        power_first = np.sum((point - first.center) ** 2) - first.radius ** 2
        power_second = np.sum((point - second.center) ** 2) - second.radius ** 2

        assert power_first == pytest.approx(power_second)


def test_radical_center_has_equal_power_to_three_circles():
    circles = (
        Circle(0.0, 0.0, 3.0),
        Circle(9.0, 1.0, 4.0),
        Circle(4.0, 8.0, 2.0),
    )

    center = radical_center(*circles)

    assert center is not None

    powers = [
        float(np.sum((center - circle.center) ** 2) - circle.radius ** 2)
        for circle in circles
    ]

    assert powers[0] == pytest.approx(powers[1])
    assert powers[1] == pytest.approx(powers[2])


def test_radical_center_is_none_for_collinear_centers():
    circles = (
        Circle(-4.0, 0.0, 1.0),
        Circle(0.0, 0.0, 1.5),
        Circle(6.0, 0.0, 2.0),
    )

    assert radical_center(*circles) is None


# ======================================================================
# Common external tangents
# ======================================================================


def test_external_tangents_touch_both_circles():
    first = Circle(0.0, 0.0, 2.0)
    second = Circle(9.0, 3.0, 4.0)

    pairs = external_tangent_points(first, second)

    assert len(pairs) == 2

    for point_first, point_second in pairs:

        assert np.linalg.norm(point_first - first.center) == pytest.approx(
            first.radius
        )
        assert np.linalg.norm(point_second - second.center) == pytest.approx(
            second.radius
        )

        # The connecting segment is orthogonal to both radii, which is
        # exactly what makes the line a common tangent.
        direction = normalize(point_second - point_first)

        assert np.dot(direction, point_first - first.center) == pytest.approx(
            0.0, abs=1e-9
        )
        assert np.dot(
            direction, point_second - second.center
        ) == pytest.approx(0.0, abs=1e-9)


def test_external_tangents_of_equal_circles_are_parallel_offsets():
    first = Circle(0.0, 0.0, 3.0)
    second = Circle(10.0, 0.0, 3.0)

    pairs = external_tangent_points(first, second)

    offsets = sorted(float(pair[0][1]) for pair in pairs)

    assert offsets == pytest.approx([-3.0, 3.0])


def test_external_tangent_rejects_a_nested_circle():
    outer = Circle(0.0, 0.0, 10.0)
    inner = Circle(1.0, 0.0, 2.0)

    with pytest.raises(ValueError):
        external_tangent_points(outer, inner)


# ======================================================================
# The problem of Apollonius
# ======================================================================


def test_apollonius_solutions_touch_all_three_circles():
    circles = (
        Circle(-3.0, 0.0, 1.0),
        Circle(0.0, 1.0, 1.0),
        Circle(3.0, 0.0, 1.0),
    )

    solutions = apollonius_circles(*circles)

    assert len(solutions) == 2

    for center, signed_radius in solutions:
        for circle in circles:

            distance = float(np.linalg.norm(center - circle.center))

            # Matching orientation tangency.
            assert distance == pytest.approx(abs(signed_radius - circle.radius))


def test_apollonius_contact_points_of_a_symmetric_triple():
    circles = (
        Circle(-3.0, 0.0, 1.0),
        Circle(0.0, 1.0, 1.0),
        Circle(3.0, 0.0, 1.0),
    )

    points = apollonius_contact_points(*circles)

    assert len(points) == 2

    ordered = sorted(points, key=lambda point: point[1])

    # By symmetry the middle circle is touched at its lowest and its
    # highest point.
    assert np.allclose(ordered[0], [0.0, 0.0], atol=1e-9)
    assert np.allclose(ordered[1], [0.0, 2.0], atol=1e-9)


def test_apollonius_contact_points_lie_on_the_middle_circle():
    circles = (
        Circle(-60.0, 10.0, 30.0),
        Circle(0.0, -5.0, 26.0),
        Circle(55.0, 18.0, 22.0),
    )

    points = apollonius_contact_points(*circles)

    assert len(points) == 2

    for point in points:
        assert np.linalg.norm(
            point - circles[1].center
        ) == pytest.approx(circles[1].radius)


def test_apollonius_falls_back_for_collinear_centers():
    circles = (
        Circle(-60.0, 0.0, 25.0),
        Circle(0.0, 0.0, 25.0),
        Circle(60.0, 0.0, 25.0),
    )

    assert apollonius_circles(*circles) == []

    points = apollonius_contact_points(*circles)

    assert len(points) == 2

    for point in points:
        assert np.linalg.norm(
            point - circles[1].center
        ) == pytest.approx(circles[1].radius)


def test_contact_point_formula_matches_a_hand_computed_case():
    circle = Circle(0.0, 1.0, 1.0)

    point = contact_point_with(circle, np.array([0.0, -4.0]), 6.0)

    assert np.allclose(point, [0.0, 2.0])


# ======================================================================
# Admissibility
# ======================================================================


def test_a_simple_chain_is_admissible():
    circles = [Circle(60.0 * index, 0.0, 40.0) for index in range(5)]

    assert check_admissibility(circles) == []


def test_distant_circles_may_not_overlap():
    circles = [
        Circle(0.0, 0.0, 40.0),
        Circle(300.0, 0.0, 20.0),
        Circle(600.0, 0.0, 20.0),
        Circle(20.0, 0.0, 40.0),
    ]

    messages = check_admissibility(circles)

    assert any("not neighbours" in message for message in messages)


def test_a_swallowed_circle_is_reported():
    circles = [
        Circle(-40.0, 0.0, 70.0),
        Circle(0.0, 0.0, 8.0),
        Circle(40.0, 0.0, 70.0),
    ]

    messages = check_admissibility(circles)

    assert any("swallowed" in message for message in messages)


# ======================================================================
# Curve primitives
# ======================================================================


def test_hermite_arc_matches_its_boundary_conditions():
    start = np.array([0.0, 0.0])
    end = np.array([10.0, 4.0])
    start_tangent = np.array([3.0, 9.0])
    end_tangent = np.array([5.0, -2.0])

    samples = 201
    arc = hermite_arc(start, end, start_tangent, end_tangent, samples=samples)

    assert np.allclose(arc[0], start)
    assert np.allclose(arc[-1], end)

    step = 1.0 / (samples - 1)

    numeric_start = (arc[1] - arc[0]) / step
    numeric_end = (arc[-1] - arc[-2]) / step

    assert np.allclose(numeric_start, start_tangent, atol=0.2)
    assert np.allclose(numeric_end, end_tangent, atol=0.2)


def test_circular_arc_stays_on_the_circle_and_uses_the_chosen_sweep():
    circle = Circle(2.0, -1.0, 5.0)

    arc = circular_arc(
        circle,
        start_angle=0.0,
        end_angle=math.pi,
        through_angle=-math.pi / 2.0,
        samples=64,
    )

    distances = np.linalg.norm(arc - circle.center, axis=1)

    assert np.allclose(distances, circle.radius)

    # The sweep was forced through the lowest point of the circle.
    assert arc[:, 1].min() == pytest.approx(circle.y - circle.radius, abs=1e-2)


def test_de_casteljau_matches_the_bernstein_form():
    control = np.array([[0.0, 0.0], [1.0, 4.0], [5.0, -2.0], [7.0, 3.0]])
    parameters = np.linspace(0.0, 1.0, 11)

    degree = control.shape[0] - 1

    expected = np.zeros((parameters.size, 2))

    for index in range(degree + 1):
        weight = (
            math.comb(degree, index)
            * (1.0 - parameters) ** (degree - index)
            * parameters ** index
        )
        expected += weight.reshape(-1, 1) * control[index]

    assert np.allclose(de_casteljau(control, parameters), expected)


def test_de_casteljau_interpolates_the_end_control_points():
    control = np.array([[1.0, 2.0], [9.0, 9.0], [4.0, -3.0]])

    values = de_casteljau(control, np.array([0.0, 1.0]))

    assert np.allclose(values[0], control[0])
    assert np.allclose(values[1], control[-1])


def test_de_casteljau_handles_scalar_control_values():
    radii = np.array([10.0, 30.0, 20.0])

    values = de_casteljau(radii, np.array([0.0, 0.5, 1.0]))

    assert values.shape == (3,)
    assert values[0] == pytest.approx(10.0)
    assert values[1] == pytest.approx(0.25 * 10.0 + 0.5 * 30.0 + 0.25 * 20.0)
    assert values[2] == pytest.approx(20.0)


def test_bezier_derivative_matches_a_numeric_derivative():
    control = np.array([[0.0, 0.0], [2.0, 6.0], [8.0, 1.0], [9.0, 9.0]])

    derivative_control = bezier_derivative_control(control)

    t = np.array([0.17, 0.5, 0.83])
    delta = 1e-6

    analytic = de_casteljau(derivative_control, t)

    numeric = (
        de_casteljau(control, t + delta) - de_casteljau(control, t - delta)
    ) / (2.0 * delta)

    assert np.allclose(analytic, numeric, atol=1e-4)
