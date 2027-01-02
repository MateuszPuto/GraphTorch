import pytest
import torch

from pirion.geometric import Graph


@pytest.fixture
def directed_graph():
    features = torch.randn(4, 3)

    adjacency = torch.tensor([
        [0, 1, 1, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [1, 0, 0, 0],
    ], dtype=torch.float32)

    return Graph(features, adjacency, directed=True)


def test_sweep_incoming(directed_graph):
    indices, mask = directed_graph.sweep()

    expected = torch.tensor([
        [3, 0],
        [0, 0],
        [0, 1],
        [2, 0],
    ])

    expected_mask = torch.tensor([
        [True, False],
        [True, False],
        [True, True],
        [True, False],
    ])

    assert torch.equal(indices, expected)
    assert torch.equal(mask, expected_mask)


def test_sweep_outgoing(directed_graph):
    indices, mask = directed_graph.sweep(direction="outgoing")

    expected = torch.tensor([
        [1, 2],
        [2, 0],
        [3, 0],
        [0, 0],
    ])

    expected_mask = torch.tensor([
        [True, True],
        [True, False],
        [True, False],
        [True, False],
    ])

    assert torch.equal(indices, expected)
    assert torch.equal(mask, expected_mask)


def test_sweep_explicit_neighborhood_size(directed_graph):
    indices, mask = directed_graph.sweep(neighborhood_size=3)

    assert indices.shape == (4, 3)
    assert mask.shape == (4, 3)


def test_sweep_without_padding(directed_graph):
    with pytest.raises(ValueError):
        directed_graph.sweep(
            neighborhood_size=3,
            padding=False,
        )


def test_sweep_neighborhood_too_small(directed_graph):
    with pytest.raises(ValueError):
        directed_graph.sweep(neighborhood_size=1)


def test_sweep_invalid_direction(directed_graph):
    with pytest.raises(ValueError):
        directed_graph.sweep(direction="both")


def test_sweep_empty_neighborhoods():
    features = torch.randn(3, 4)
    adjacency = torch.zeros(3, 3)

    graph = Graph(features, adjacency)

    indices, mask = graph.sweep()

    assert indices.shape == (3, 0)
    assert mask.shape == (3, 0)
    assert not mask.any()


def test_sweep_zero_neighborhood_size(directed_graph):
    with pytest.raises(ValueError):
        directed_graph.sweep(neighborhood_size=0)


def test_sweep_weighted_adjacency():
    features = torch.randn(3, 4)

    adjacency = torch.tensor([
        [0, 2, 0],
        [0, 0, 5],
        [3, 0, 0],
    ], dtype=torch.float32)

    graph = Graph(features, adjacency)

    indices, mask = graph.sweep()

    assert torch.equal(
        indices,
        torch.tensor([[2], [0], [1]]),
    )
    assert mask.all()
