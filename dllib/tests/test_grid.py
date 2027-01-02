import pytest
import torch

from pirion.manifolds import Grid


@pytest.fixture
def grid():
    return Grid(
        points=torch.arange(9),
        shape=(3, 3),
    )


def test_grid_construction(grid):
    assert len(grid) == 9
    assert grid.height == 3
    assert grid.width == 3
    assert grid.dimension == 2


def test_grid_neighborhood_center(grid):
    assert grid.neighborhood(4) == [
        0, 1, 2, 3, 5, 6, 7, 8
    ]


def test_grid_neighborhood_corner(grid):
    assert grid.neighborhood(0) == [1, 3, 4]


def test_grid_neighborhood_invalid_point(grid):
    with pytest.raises(ValueError):
        grid.neighborhood(10)


def test_grid_sweep_shape(grid):
    indices, mask = grid.sweep((3, 3))

    assert indices.shape == (9, 9)
    assert mask.shape == (9, 9)


def test_grid_sweep_center_order(grid):
    indices, mask = grid.sweep((3, 3))

    assert torch.equal(
        indices[4],
        torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8]),
    )

    assert mask[4].all()


def test_grid_sweep_corner_padding(grid):
    indices, mask = grid.sweep((3, 3))

    assert torch.equal(
        indices[0],
        torch.tensor([0, 0, 0, 0, 0, 1, 0, 3, 4]),
    )

    assert torch.equal(
        mask[0],
        torch.tensor([
            False, False, False,
            False, True, True,
            False, True, True,
        ]),
    )


def test_grid_sweep_without_padding(grid):
    indices = grid.sweep((3, 3), padding=False)

    assert indices.shape == (1, 9)

    assert torch.equal(
        indices[0],
        torch.arange(9),
    )


def test_grid_sweep_rectangular_kernel(grid):
    indices, mask = grid.sweep((2, 3))

    assert indices.shape == (9, 6)
    assert mask.shape == (9, 6)


def test_grid_sweep_kernel_larger_than_grid(grid):
    indices, mask = grid.sweep((5, 5))

    assert indices.shape == (9, 25)
    assert mask.shape == (9, 25)

    assert mask.sum() == 81


def test_grid_sweep_empty_valid_windows(grid):
    indices = grid.sweep((4, 4), padding=False)

    assert indices.shape == (0, 16)


def test_grid_invalid_shape():
    with pytest.raises(ValueError):
        Grid(torch.arange(9), (2, 2))


@pytest.mark.parametrize(
    "shape",
    [
        (0, 3),
        (3, 0),
        (-1, 3),
        (3, -1),
    ],
)
def test_grid_invalid_dimensions(shape):
    with pytest.raises(ValueError):
        Grid(torch.arange(9), shape)


@pytest.mark.parametrize(
    "kernel_size",
    [
        (0, 3),
        (3, 0),
        (-1, 3),
        (3, -1),
        (3,),
        (3, 3, 3),
        (2.5, 3),
        (True, 3),
    ],
)
def test_grid_invalid_kernel_size(grid, kernel_size):
    with pytest.raises(ValueError):
        grid.sweep(kernel_size)
