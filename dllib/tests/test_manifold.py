import pytest
import torch

from src.pirion.geometric import TopologicalSpace, Manifold


@pytest.fixture
def points():
    return torch.tensor([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ])


@pytest.fixture
def neighborhood():
    connections = {
        0: [1, 2],
        1: [0, 3],
        2: [0, 3],
        3: [1, 2],
    }

    return lambda point: connections[int(point)]


@pytest.fixture
def manifold(points, neighborhood):
    return Manifold(
        points=points,
        neighborhood=neighborhood,
        dimension=2,
    )


# Construction

def test_manifold_construction(points, neighborhood):
    manifold = Manifold(points, neighborhood, dimension=2)

    assert manifold.dimension == 2
    assert manifold.points is points
    assert manifold.neighborhood_fn is neighborhood


def test_manifold_is_topological_space(manifold):
    assert isinstance(manifold, TopologicalSpace)


def test_manifold_inherits_points(manifold):
    assert len(manifold) == 4
    assert torch.equal(manifold.points, torch.tensor([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ]))


# Dimensionality

@pytest.mark.parametrize("dimension", [1, 2, 3, 4, 10])
def test_manifold_accepts_positive_dimensions(points, neighborhood, dimension):
    manifold = Manifold(points, neighborhood, dimension)
    assert manifold.dimension == dimension


@pytest.mark.parametrize("dimension", [0, -1, -2])
def test_manifold_rejects_non_positive_dimensions(
    points, neighborhood, dimension
):
    with pytest.raises(ValueError):
        Manifold(points, neighborhood, dimension)


@pytest.mark.parametrize("dimension", [1.5, 2.0, "2", None, [2]])
def test_manifold_rejects_non_integer_dimensions(
    points, neighborhood, dimension
):
    with pytest.raises(ValueError):
        Manifold(points, neighborhood, dimension)


# Neighborhood behavior

def test_manifold_neighborhood(manifold):
    assert manifold.neighborhood(0) == [1, 2]
    assert manifold.neighborhood(1) == [0, 3]


def test_manifold_neighborhood_of_isolated_point(points):
    manifold = Manifold(
        points=points,
        neighborhood=lambda point: [],
        dimension=2,
    )

    assert manifold.neighborhood(0) == []


def test_manifold_rejects_point_outside_domain(manifold):
    with pytest.raises(ValueError):
        manifold.neighborhood(torch.tensor([5.0, 5.0]))


# Dimensionality is independent of point representation

def test_manifold_dimension_is_not_point_shape(neighborhood):
    points = torch.arange(16).reshape(4, 4)

    manifold = Manifold(
        points=points,
        neighborhood=neighborhood,
        dimension=2,
    )

    assert manifold.dimension == 2
    assert manifold.points.shape == (4, 4)
