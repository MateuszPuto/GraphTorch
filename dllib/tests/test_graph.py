import torch
import pytest

from src.pirion.geometric import Graph


@pytest.fixture
def graph():
    vertices = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [2.0, 1.0],
    ])

    adjacency = torch.tensor([
        [1.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 3.0, 0.0],
        [0.0, 0.0, 0.0, 4.0],
        [0.0, 0.0, 0.0, 0.0],
    ])

    return Graph(vertices, adjacency, directed=True)


def test_initialization(graph):
    assert graph.num_vertices() == 4
    assert graph.directed is True

    assert torch.equal(
        graph.vertices,
        torch.tensor([
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, 1.0],
        ])
    )


def test_num_edges(graph):
    assert graph.num_edges() == 4


def test_neighbors(graph):
    assert torch.equal(
        graph.neighbors(0, direction="out"),
        torch.tensor([0, 1])
    )

    assert torch.equal(
        graph.neighbors(2, direction="out"),
        torch.tensor([3])
    )

    assert torch.equal(
        graph.neighbors(2, direction="in"),
        torch.tensor([1])
    )


def test_degree(graph):
    assert graph.degree(0) == 2
    assert graph.degree(2) == 1

    assert graph.degree(0, direction="in") == 1
    assert graph.degree(2, direction="in") == 1


def test_weighted_degree(graph):
    assert graph.degree(0, weighted=True).item() == pytest.approx(3.0)
    assert graph.degree(2, weighted=True).item() == pytest.approx(4.0)

    assert graph.degree(
        2, direction="in", weighted=True
    ).item() == pytest.approx(3.0)


def test_degrees(graph):
    assert torch.equal(
        graph.degrees(),
        torch.tensor([2, 1, 1, 0])
    )

    assert torch.equal(
        graph.degrees(direction="in"),
        torch.tensor([1, 1, 1, 1])
    )

    assert torch.allclose(
        graph.degrees(weighted=True),
        torch.tensor([3.0, 3.0, 4.0, 0.0])
    )


def test_has_edge(graph):
    assert graph.has_edge(0, 1)
    assert graph.has_edge(0, 0)
    assert not graph.has_edge(1, 0)


def test_add_edge(graph):
    graph.add_edge(3, 0, weight=2.5)

    assert graph.has_edge(3, 0)
    assert graph.adjacency[3, 0].item() == pytest.approx(2.5)


def test_remove_edge(graph):
    graph.remove_edge(0, 1)

    assert not graph.has_edge(0, 1)
    assert graph.num_edges() == 3

def test_permute_preserves_connectivity():
    vertices = torch.arange(4).float().unsqueeze(1)

    adjacency = torch.tensor([
        [0., 1., 0., 0.],
        [0., 0., 1., 0.],
        [1., 0., 0., 1.],
        [0., 0., 0., 0.],
    ])

    graph = Graph(vertices, adjacency, directed=True)
    permuted = graph.permute()

    # Recover the original vertex ordering.
    indices = permuted.vertices.squeeze(1).long()

    expected_adjacency = adjacency[indices][:, indices]

    assert torch.equal(permuted.adjacency, expected_adjacency)

def test_invalid_vertices():
    with pytest.raises(ValueError):
        Graph(torch.randn(4), torch.zeros(4, 4))


def test_invalid_adjacency_shape():
    with pytest.raises(ValueError):
        Graph(torch.randn(4, 2), torch.zeros(3, 3))


def test_invalid_neighbor_index(graph):
    with pytest.raises(IndexError):
        graph.neighbors(10)


def test_invalid_direction(graph):
    with pytest.raises(ValueError):
        graph.neighbors(0, direction="both")
