import pytest
import torch
import torch.nn as nn

from pirion.operators import Attention


@pytest.fixture
def attention():
    return Attention(embedding_size=8, num_heads=2)


def test_attention_output_shape(attention):
    features = torch.randn(5, 8)

    output = attention(features)

    assert output.shape == (5, 8)


def test_attention_multiple_heads():
    features = torch.randn(5, 16)

    attention = Attention(embedding_size=16, num_heads=4)

    output = attention(features)

    assert output.shape == features.shape


def test_attention_single_head():
    features = torch.randn(5, 8)

    attention = Attention(embedding_size=8, num_heads=1)

    output = attention(features)

    assert output.shape == features.shape


def test_attention_batched(attention):
    features = torch.randn(3, 5, 8)

    output = attention(features)

    assert output.shape == features.shape


def test_attention_with_adjacency(attention):
    features = torch.randn(5, 8)
    adjacency = torch.ones(5, 5)

    output = attention(features, adjacency)

    assert output.shape == features.shape


def test_attention_batched_adjacency(attention):
    features = torch.randn(3, 5, 8)
    adjacency = torch.ones(3, 5, 5)

    output = attention(features, adjacency)

    assert output.shape == features.shape


def test_attention_shared_batched_adjacency(attention):
    features = torch.randn(3, 5, 8)
    adjacency = torch.ones(5, 5)

    output = attention(features, adjacency)

    assert output.shape == features.shape


def test_attention_respects_directed_edges():
    attention = Attention(embedding_size=4, num_heads=1)

    # Remove learned transformations to make the behavior deterministic.
    with torch.no_grad():
        for layer in (
            attention.query,
            attention.key,
            attention.value,
            attention.output,
        ):
            layer.weight.copy_(torch.eye(4))
            layer.bias.zero_()

    features = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])

    adjacency = torch.tensor([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ])

    output = attention(features, adjacency)

    # Edge 0 -> 1 means node 1 receives information from node 0.
    # Node 0 has no incoming edges.
    assert torch.all(output[0] == 0)

    # Node 1 receives information from node 0.
    assert torch.allclose(output[1], features[0])

    # Node 2 has no incoming edges.
    assert torch.all(output[2] == 0)


def test_attention_ignores_adjacency_magnitudes(attention):
    features = torch.randn(5, 8)

    adjacency_binary = torch.tensor([
        [0, 1, 0, 1, 0],
        [1, 0, 1, 0, 0],
        [0, 1, 0, 0, 1],
        [0, 0, 1, 0, 0],
        [1, 0, 0, 1, 0],
    ], dtype=torch.float32)

    adjacency_weighted = adjacency_binary * 7.5

    output_binary = attention(features, adjacency_binary)
    output_weighted = attention(features, adjacency_weighted)

    assert torch.allclose(output_binary, output_weighted)


def test_attention_isolated_nodes_receive_zero(attention):
    features = torch.randn(4, 8)

    adjacency = torch.tensor([
        [0, 1, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 1, 0],
    ], dtype=torch.float32)

    output = attention(features, adjacency)

    # Nodes 0 and 3 have no incoming edges.
    assert torch.all(output[0] == 0)
    assert torch.all(output[3] == 0)


def test_attention_without_self_loops(attention):
    features = torch.randn(4, 8)

    adjacency = torch.zeros(4, 4)

    output = attention(features, adjacency)

    assert torch.all(output == 0)


def test_attention_gradients(attention):
    features = torch.randn(5, 8, requires_grad=True)

    output = attention(features)
    loss = output.sum()

    loss.backward()

    assert features.grad is not None

    for layer in (
        attention.query,
        attention.key,
        attention.value,
        attention.output,
    ):
        assert layer.weight.grad is not None
        assert layer.bias.grad is not None


def test_attention_with_adjacency_gradients(attention):
    features = torch.randn(5, 8, requires_grad=True)
    adjacency = torch.ones(5, 5)

    output = attention(features, adjacency)

    output.sum().backward()

    assert features.grad is not None
    assert attention.query.weight.grad is not None
    assert attention.key.weight.grad is not None
    assert attention.value.weight.grad is not None


def test_attention_invalid_embedding_size():
    with pytest.raises(ValueError):
        Attention(embedding_size=7, num_heads=2)


def test_attention_invalid_num_heads():
    with pytest.raises(ValueError):
        Attention(embedding_size=8, num_heads=0)


def test_attention_invalid_feature_dimension(attention):
    features = torch.randn(5, 4)

    with pytest.raises(ValueError):
        attention(features)


def test_attention_invalid_feature_rank(attention):
    features = torch.randn(8)

    with pytest.raises(ValueError):
        attention(features)


def test_attention_invalid_adjacency_shape(attention):
    features = torch.randn(5, 8)
    adjacency = torch.ones(4, 4)

    with pytest.raises(ValueError):
        attention(features, adjacency)


def test_attention_negative_adjacency(attention):
    features = torch.randn(5, 8)
    adjacency = torch.ones(5, 5)
    adjacency[0, 1] = -1

    with pytest.raises(ValueError):
        attention(features, adjacency)


def test_attention_nonfinite_adjacency(attention):
    features = torch.randn(5, 8)
    adjacency = torch.ones(5, 5)
    adjacency[0, 1] = float("nan")

    with pytest.raises(ValueError):
        attention(features, adjacency)


def test_attention_adjacency_batch_mismatch(attention):
    features = torch.randn(3, 5, 8)
    adjacency = torch.ones(2, 5, 5)

    with pytest.raises(ValueError):
        attention(features, adjacency)
