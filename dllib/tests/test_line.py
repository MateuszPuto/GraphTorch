import pytest
import torch

from pirion.manifolds import Line


@pytest.fixture
def line():
    return Line(torch.arange(5))


def test_line_construction(line):
    assert len(line) == 5
    assert line.dimension == 1


def test_line_neighborhood(line):
    assert line.neighborhood(2) == [1, 3]


def test_line_neighborhood_at_start(line):
    assert line.neighborhood(0) == [1]


def test_line_neighborhood_at_end(line):
    assert line.neighborhood(4) == [3]


def test_line_neighborhood_invalid_point(line):
    with pytest.raises(ValueError):
        line.neighborhood(10)


def test_line_sweep_shape(line):
    indices, mask = line.sweep(neighborhood_size=3)

    assert indices.shape == (5, 3)
    assert mask.shape == (5, 3)


def test_line_sweep_centered_order(line):
    indices, mask = line.sweep(neighborhood_size=3)

    assert torch.equal(
        indices[2],
        torch.tensor([1, 2, 3]),
    )

    assert mask[2].all()


def test_line_sweep_zero_padding(line):
    indices, mask = line.sweep(neighborhood_size=3)

    assert torch.equal(
        indices[0],
        torch.tensor([0, 0, 1]),
    )

    assert torch.equal(
        mask[0],
        torch.tensor([False, True, True]),
    )


def test_line_sweep_end_padding(line):
    indices, mask = line.sweep(neighborhood_size=3)

    assert torch.equal(
        indices[-1],
        torch.tensor([3, 4, 0]),
    )

    assert torch.equal(
        mask[-1],
        torch.tensor([True, True, False]),
    )


def test_line_sweep_without_padding(line):
    indices = line.sweep(
        neighborhood_size=3,
        padding=False,
    )

    assert indices.shape == (3, 3)

    assert torch.equal(
        indices,
        torch.tensor([
            [0, 1, 2],
            [1, 2, 3],
            [2, 3, 4],
        ]),
    )


def test_line_sweep_kernel_larger_than_line(line):
    indices, mask = line.sweep(neighborhood_size=7)

    assert indices.shape == (5, 7)
    assert mask.sum() == 23


def test_line_sweep_invalid_kernel_size(line):
    for size in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            line.sweep(neighborhood_size=size)


def test_line_sweep_empty_line():
    line = Line(torch.tensor([]))

    indices, mask = line.sweep(neighborhood_size=3)

    assert indices.shape == (0, 3)
    assert mask.shape == (0, 3)
