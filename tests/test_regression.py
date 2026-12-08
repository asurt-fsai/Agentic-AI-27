from fsai_agents.evaluation.regression import has_dropped


def test_lower_score_is_a_drop():
    assert has_dropped(0.7, 0.8) is True


def test_equal_score_is_not_a_drop():
    assert has_dropped(0.8, 0.8) is False


def test_higher_score_is_not_a_drop():
    assert has_dropped(0.9, 0.8) is False


def test_small_dip_inside_tolerance_is_not_a_drop():
    assert has_dropped(0.78, 0.8, tolerance=0.05) is False


def test_dip_beyond_tolerance_is_a_drop():
    assert has_dropped(0.7, 0.8, tolerance=0.05) is True
