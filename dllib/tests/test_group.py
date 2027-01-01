import pytest

from src.pirion.geometric import Group


@pytest.fixture
def cyclic_group():
    return Group(
        points=[0, 1, 2, 3],
        binary_op=lambda a, b: (a + b) % 4,
        identity=0,
        inverse=lambda a: (-a) % 4
    )


def test_initialization(cyclic_group):
    assert cyclic_group.points == [0, 1, 2, 3]
    assert cyclic_group.identity == 0
    assert len(cyclic_group) == 4


def test_contains(cyclic_group):
    assert cyclic_group.contains(0)
    assert cyclic_group.contains(3)
    assert not cyclic_group.contains(4)


def test_combine(cyclic_group):
    assert cyclic_group.combine(1, 2) == 3
    assert cyclic_group.combine(2, 3) == 1
    assert cyclic_group.combine(3, 1) == 0


def test_combine_invalid_element(cyclic_group):
    with pytest.raises(ValueError):
        cyclic_group.combine(1, 4)


def test_inverse(cyclic_group):
    assert cyclic_group.inverse(0) == 0
    assert cyclic_group.inverse(1) == 3
    assert cyclic_group.inverse(2) == 2
    assert cyclic_group.inverse(3) == 1


def test_inverse_invalid_element(cyclic_group):
    with pytest.raises(ValueError):
        cyclic_group.inverse(4)


def test_valid_group(cyclic_group):
    assert cyclic_group.is_valid()


def test_empty_group():
    group = Group(
        points=[],
        binary_op=lambda a, b: a + b,
        identity=0,
        inverse=lambda a: -a
    )

    assert not group.is_valid()


def test_non_associative_operation():
    group = Group(
        points=[0, 1, 2],
        binary_op=lambda a, b: (a - b) % 3,
        identity=0,
        inverse=lambda a: a
    )

    assert not group.is_valid()


def test_missing_identity():
    group = Group(
        points=[0, 1, 2],
        binary_op=lambda a, b: (a + b) % 3,
        identity=1,
        inverse=lambda a: (-a) % 3
    )

    assert not group.is_valid()


def test_invalid_inverse():
    group = Group(
        points=[0, 1, 2, 3],
        binary_op=lambda a, b: (a + b) % 4,
        identity=0,
        inverse=lambda a: a
    )

    assert not group.is_valid()


def test_closure_violation():
    group = Group(
        points=[0, 1, 2],
        binary_op=lambda a, b: a + b,
        identity=0,
        inverse=lambda a: -a
    )

    assert not group.is_valid()


def test_duplicate_elements():
    group = Group(
        points=[0, 1, 2, 2],
        binary_op=lambda a, b: (a + b) % 3,
        identity=0,
        inverse=lambda a: (-a) % 3
    )

    assert not group.is_valid()
