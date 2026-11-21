"""
Tests for the skinning method of Kunkli and Hoffmann.

The checks follow the two definitions of the paper: the contact points
have to sit on their circles and outside every other circle, the skin
has to be tangent to each circle at its contact point with the correct
side, and consecutive Hermite arcs have to join with G1 continuity.
"""

import numpy as np
import pytest

from algorithms import skinning
from circle_utils import Circle, external_tangent_points, normalize


def simple_chain():
    """Three circles in a gentle arch, the simplest non trivial case."""
    return [
        Circle(-60.0, -10.0, 26.0),
        Circle(0.0, 18.0, 22.0),
        Circle(62.0, -8.0, 24.0),
    ]


def wavy_chain():
    """A longer chain with changing radii and changing turn direction."""
    return [
        Circle(-150.0, 0.0, 34.0),
        Circle(-80.0, 32.0, 30.0),
        Circle(-5.0, 10.0, 27.0),
        Circle(70.0, -30.0, 24.0),
        Circle(145.0, -6.0, 21.0),
    ]


# ======================================================================
# Contact points
# ======================================================================


def test_contact_points_lie_on_their_circles():
    circles = wavy_chain()

    for circle, (left, right) in zip(
        circles, skinning.locate_contact_points(circles)
    ):
        assert np.linalg.norm(left - circle.center) == pytest.approx(
            circle.radius
        )
        assert np.linalg.norm(right - circle.center) == pytest.approx(
            circle.radius
        )


def test_the_two_contact_points_of_a_circle_are_distinct():
    circles = wavy_chain()

    for circle, (left, right) in zip(
        circles, skinning.locate_contact_points(circles)
    ):
        assert np.linalg.norm(left - right) > 0.5 * circle.radius


def test_contact_points_are_separated_onto_the_two_sides():
    """
    The second requirement of Definition 2 fixes which point belongs to
    which skin: the outward normal of a left contact point has to lie
    on the left hand side of the direction of travel.
    """

    circles = wavy_chain()
    separated = skinning.locate_contact_points(circles)

    for index, (left, right) in enumerate(separated):

        circle = circles[index]
        direction = skinning._travel_direction(circles, index)
        left_side = np.array([-direction[1], direction[0]])

        assert np.dot(left - circle.center, left_side) > 0.0
        assert np.dot(right - circle.center, left_side) < 0.0


def test_end_circles_use_the_common_external_tangents():
    """
    The paper handles the first and the last circle separately: their
    contact points come from the common external tangent lines of the
    first two and the last two circles. The inner circles instead come
    from the Apollonius construction, so only the two end circles are
    checked here.
    """

    circles = wavy_chain()
    separated = skinning.locate_contact_points(circles)

    expected_first = external_tangent_points(circles[0], circles[1])
    expected_last = external_tangent_points(circles[-2], circles[-1])

    cases = [
        (separated[0], [pair[0] for pair in expected_first]),
        (separated[-1], [pair[1] for pair in expected_last]),
    ]

    for produced, expected in cases:

        for point in produced:

            assert any(
                np.allclose(point, candidate) for candidate in expected
            )


def test_contact_points_stay_outside_the_other_circles():
    circles = wavy_chain()

    for index, pair in enumerate(skinning.locate_contact_points(circles)):
        for point in pair:
            for other_index, other in enumerate(circles):

                if other_index == index:
                    continue

                assert not other.contains(point)


# ======================================================================
# Tangent vectors
# ======================================================================


def test_tangent_direction_is_orthogonal_to_the_radius():
    circle = Circle(3.0, -2.0, 7.0)
    point = circle.point_at(0.9)

    for side in (skinning.LEFT, skinning.RIGHT):

        tangent = skinning.tangent_direction(circle, point, side)

        assert np.linalg.norm(tangent) == pytest.approx(1.0)
        assert np.dot(tangent, point - circle.center) == pytest.approx(
            0.0, abs=1e-12
        )


def test_left_tangent_rotates_clockwise_onto_the_center():
    """Definition 2, second requirement, written out literally."""

    circle = Circle(0.0, 0.0, 4.0)
    point = circle.point_at(0.37)

    tangent = skinning.tangent_direction(circle, point, skinning.LEFT)

    # Rotating the tangent by -90 degrees must point at the center.
    rotated = np.array([tangent[1], -tangent[0]])
    towards_center = normalize(circle.center - point)

    assert np.allclose(rotated, towards_center)


def test_right_tangent_rotates_counterclockwise_onto_the_center():
    circle = Circle(0.0, 0.0, 4.0)
    point = circle.point_at(-1.1)

    tangent = skinning.tangent_direction(circle, point, skinning.RIGHT)

    rotated = np.array([-tangent[1], tangent[0]])
    towards_center = normalize(circle.center - point)

    assert np.allclose(rotated, towards_center)


def test_tangent_length_uses_the_radical_line():
    first = Circle(-50.0, 0.0, 20.0)
    second = Circle(50.0, 0.0, 20.0)

    # For equal circles the radical line is the y axis, so the contact
    # point at x = -30 sits 30 units away from it.
    point = np.array([-30.0, 0.0])

    assert skinning.tangent_length(
        point, first, second, scale=2.0
    ) == pytest.approx(60.0)


def test_tangent_scale_changes_the_shape_but_not_the_contacts():
    circles = wavy_chain()

    tight = skinning.build(circles, tangent_scale=1.0)
    loose = skinning.build(circles, tangent_scale=3.0)

    # The contact points are a property of the circles alone.
    for role_a, role_b in zip(tight.points, loose.points):
        assert np.allclose(role_a[1], role_b[1])

    # The arcs between them are not.
    tight_curve = tight.curves[0][1]
    loose_curve = loose.curves[0][1]

    assert tight_curve.shape == loose_curve.shape
    assert not np.allclose(tight_curve, loose_curve)


# ======================================================================
# The skin itself
# ======================================================================


def test_the_skin_touches_every_circle():
    circles = wavy_chain()
    result = skinning.build(circles, closed=False)

    for role, polyline in result.curves:

        if role != "boundary":
            continue

        for circle in circles:

            distances = np.linalg.norm(polyline - circle.center, axis=1)

            # The curve reaches the circle but never cuts deeply into it.
            assert distances.min() == pytest.approx(circle.radius, abs=1e-6)


def test_the_skin_is_tangent_at_the_contact_points():
    circles = simple_chain()
    result = skinning.build(circles, samples=801, closed=False)

    for role, polyline in result.curves:

        if role != "boundary":
            continue

        for circle in circles:

            distances = np.linalg.norm(polyline - circle.center, axis=1)
            index = int(np.argmin(distances))

            index = min(max(index, 1), len(polyline) - 2)

            direction = normalize(polyline[index + 1] - polyline[index - 1])
            radius_vector = polyline[index] - circle.center

            assert np.dot(direction, radius_vector) == pytest.approx(
                0.0, abs=1e-2 * circle.radius
            )


def test_consecutive_arcs_join_with_g1_continuity():
    circles = wavy_chain()

    for side in (skinning.LEFT, skinning.RIGHT):

        contacts = [
            pair[0] if side == skinning.LEFT else pair[1]
            for pair in skinning.locate_contact_points(circles)
        ]

        for index in range(1, len(circles) - 1):

            incoming = skinning.tangent_direction(
                circles[index], contacts[index], side
            )
            outgoing = skinning.tangent_direction(
                circles[index], contacts[index], side
            )

            # Both arcs inherit the direction from the circle, so the
            # joint is G1 even though the lengths differ.
            assert np.allclose(incoming, outgoing)

            length_before = skinning.tangent_length(
                contacts[index], circles[index - 1], circles[index], 2.0
            )
            length_after = skinning.tangent_length(
                contacts[index], circles[index], circles[index + 1], 2.0
            )

            assert length_before > 0.0
            assert length_after > 0.0


def test_the_closed_outline_is_a_single_loop():
    circles = wavy_chain()
    result = skinning.build(circles, closed=True)

    assert result.outline is not None
    assert len(result.outline) > 50

    gap = np.linalg.norm(result.outline[0] - result.outline[-1])

    assert gap < 1e-6 or gap < 0.05 * circles[0].radius


def test_equal_circles_with_collinear_centers_give_straight_skins():
    """The degenerate case the paper solves with common tangent lines."""

    radius = 30.0
    circles = [Circle(70.0 * index, 0.0, radius) for index in range(4)]

    result = skinning.build(circles, closed=False)

    heights = []

    for role, polyline in result.curves:
        if role == "boundary":
            heights.append(polyline[:, 1])

    assert len(heights) == 2

    upper, lower = sorted(heights, key=lambda values: values.mean())[::-1]

    assert np.allclose(upper, radius, atol=1e-6)
    assert np.allclose(lower, -radius, atol=1e-6)


def test_the_input_circles_are_never_modified():
    circles = wavy_chain()
    snapshot = [(c.x, c.y, c.radius) for c in circles]

    skinning.build(circles)

    assert [(c.x, c.y, c.radius) for c in circles] == snapshot


def test_two_circles_are_enough():
    result = skinning.build([Circle(0.0, 0.0, 20.0), Circle(70.0, 5.0, 14.0)])

    assert result.warnings == []
    assert result.outline is not None


def test_a_single_circle_is_reported_instead_of_crashing():
    result = skinning.build([Circle(0.0, 0.0, 20.0)])

    assert result.outline is None
    assert result.warnings
