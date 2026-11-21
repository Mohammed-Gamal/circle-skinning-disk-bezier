"""Every shipped example configuration must work with both methods."""

import numpy as np
import pytest

import presets
from algorithms import ALGORITHMS
from circle_utils import Circle, check_admissibility


@pytest.mark.parametrize("name", list(presets.PRESETS))
def test_preset_returns_circles(name):
    circles = presets.load(name)

    assert len(circles) >= 3
    assert all(isinstance(circle, Circle) for circle in circles)
    assert all(circle.radius > 0.0 for circle in circles)


@pytest.mark.parametrize("name", list(presets.PRESETS))
def test_preset_is_an_admissible_configuration(name):
    assert check_admissibility(presets.load(name)) == []


@pytest.mark.parametrize("name", list(presets.PRESETS))
@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
def test_every_method_builds_a_closed_shape(name, algorithm):
    result = ALGORITHMS[algorithm](presets.load(name))

    assert result.warnings == []
    assert result.outline is not None
    assert np.all(np.isfinite(result.outline))

    for _, polyline in result.curves:
        assert np.all(np.isfinite(polyline))


def test_load_rejects_an_unknown_name():
    with pytest.raises(KeyError):
        presets.load("no such preset")


def test_presets_are_independent_copies():
    first = presets.load(presets.DEFAULT_PRESET)
    second = presets.load(presets.DEFAULT_PRESET)

    assert first is not second
    assert [(c.x, c.y, c.radius) for c in first] == [
        (c.x, c.y, c.radius) for c in second
    ]
