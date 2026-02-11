import pytest

from advising import _make_actions


@pytest.mark.parametrize(
    "ncourses,max_actions,nactions",
    [
        (1, 1, 1),
        (2, 1, 2),
        (3, 2, 6),
        (4, 3, 14),
        (4, 4, 15),
        (5, 2, 15),
    ],
)
def test_make_actions(ncourses, max_actions, nactions):
    actions = _make_actions(ncourses, max_actions)
    assert len(actions) == nactions
