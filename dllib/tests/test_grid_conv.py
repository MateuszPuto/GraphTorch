import torch

from pirion.manifolds import Grid
from pirion.operators import Convolution

def test_convolution_grid_output_shape():
    grid = Grid(
        points=torch.arange(25),
        shape=(5, 5),
    )

    conv = Convolution(
        in_features=2,
        out_features=4,
        kernel_size=(3, 3),
    )

    features = torch.randn(25, 2)
    output = conv(features, grid)

    assert output.shape == (25, 4)


def test_convolution_grid_position_dependent_weights():
    grid = Grid(
        points=torch.arange(9),
        shape=(3, 3),
    )

    conv = Convolution(1, 1, kernel_size=(3, 3))

    with torch.no_grad():
        conv.weight[:, 0, 0] = torch.arange(1, 10, dtype=torch.float)
        conv.bias.zero_()

    features = torch.arange(1, 10, dtype=torch.float).unsqueeze(-1)
    output = conv(features, grid)

    # Center window contains all nine grid positions in row-major order.
    expected = torch.dot(
        torch.arange(1, 10, dtype=torch.float),
        torch.arange(1, 10, dtype=torch.float),
    )

    assert torch.isclose(output[4, 0], expected)


def test_convolution_grid_padding():
    grid = Grid(
        points=torch.arange(9),
        shape=(3, 3),
    )

    conv = Convolution(1, 1, kernel_size=(3, 3))

    with torch.no_grad():
        conv.weight.fill_(1.0)
        conv.bias.zero_()

    features = torch.ones(9, 1)
    output = conv(features, grid)

    # Corner has only four valid positions in its 3x3 window.
    assert torch.isclose(output[0, 0], torch.tensor(4.0))

    # Center has all nine positions.
    assert torch.isclose(output[4, 0], torch.tensor(9.0))


def test_convolution_grid_stride():
    grid = Grid(
        points=torch.arange(25),
        shape=(5, 5),
    )

    conv = Convolution(1, 2, kernel_size=(3, 3))
    features = torch.randn(25, 1)

    output = conv(features, grid, stride=2)

    assert output.shape == (13, 2)


def test_convolution_grid_rectangular_kernel():
    grid = Grid(
        points=torch.arange(25),
        shape=(5, 5),
    )

    conv = Convolution(1, 3, kernel_size=(2, 3))
    features = torch.randn(25, 1)

    output = conv(features, grid)

    assert output.shape == (25, 3)


def test_convolution_grid_gradient():
    grid = Grid(
        points=torch.arange(9),
        shape=(3, 3),
    )

    conv = Convolution(2, 3, kernel_size=(3, 3))
    features = torch.randn(9, 2, requires_grad=True)

    output = conv(features, grid)
    loss = output.sum()
    loss.backward()

    assert features.grad is not None
    assert conv.weight.grad is not None
    assert conv.bias.grad is not None
