import pytest
import torch
import torch.nn as nn

from pirion.operators import MessagePassing


def test_message_passing_sum():
    features = torch.tensor([[1.0], [2.0], [3.0]])

    adjacency = torch.tensor([
        [0., 1., 1.],
        [0., 0., 1.],
        [0., 0., 0.],
    ])

    mp = MessagePassing(aggregation="sum")
    output = mp(features, adjacency)

    # Node 0 receives nothing.
    # Node 1 receives from node 0.
    # Node 2 receives from nodes 0 and 1.
    expected = torch.tensor([[1.0], [3.0], [6.0]])

    assert torch.allclose(output, expected)


def test_message_passing_mean():
    features = torch.tensor([[1.0], [2.0], [3.0]])

    adjacency = torch.tensor([
        [0., 1., 1.],
        [0., 0., 1.],
        [0., 0., 0.],
    ])

    mp = MessagePassing(aggregation="mean")
    output = mp(features, adjacency)

    expected = torch.tensor([[1.0], [3.0], [4.5]])

    assert torch.allclose(output, expected)


def test_message_passing_max():
    features = torch.tensor([[1.0], [2.0], [3.0]])

    adjacency = torch.tensor([
        [0., 1., 1.],
        [0., 0., 1.],
        [0., 0., 0.],
    ])

    mp = MessagePassing(aggregation="max")
    output = mp(features, adjacency)

    expected = torch.tensor([[1.0], [3.0], [5.0]])

    assert torch.allclose(output, expected)


def test_message_passing_batch():
    features = torch.randn(4, 3, 5)
    adjacency = torch.eye(3)

    mp = MessagePassing()
    output = mp(features, adjacency)

    assert output.shape == (4, 3, 5)
    assert torch.allclose(output, 2 * features)


def test_message_passing_batched_adjacency():
    features = torch.randn(4, 3, 5)
    adjacency = torch.eye(3).expand(4, -1, -1)

    mp = MessagePassing()
    output = mp(features, adjacency)

    assert output.shape == features.shape


def test_message_passing_self_loops():
    features = torch.tensor([[2.0], [3.0]])

    adjacency = torch.eye(2)

    mp = MessagePassing()
    output = mp(features, adjacency)

    assert torch.allclose(output, 2 * features)


def test_message_passing_no_automatic_self_loops():
    features = torch.tensor([[2.0], [3.0]])

    adjacency = torch.zeros(2, 2)

    mp = MessagePassing()
    output = mp(features, adjacency)

    assert torch.allclose(output, features)


def test_message_passing_weighted_adjacency():
    features = torch.tensor([[1.0], [2.0]])

    adjacency = torch.tensor([
        [0., 2.],
        [3., 0.],
    ])

    mp = MessagePassing(aggregation="sum")
    output = mp(features, adjacency)

    expected = torch.tensor([[7.0], [4.0]])

    assert torch.allclose(output, expected)


def test_message_passing_weighted_mean():
    features = torch.tensor([[1.0], [2.0], [3.0]])

    adjacency = torch.tensor([
        [0., 2., 1.],
        [0., 0., 3.],
        [0., 0., 0.],
    ])

    mp = MessagePassing(aggregation="mean")
    output = mp(features, adjacency)

    # Node 2 receives:
    # (1 * 1 + 2 * 3) / (1 + 3) = 1.75
    expected = torch.tensor([[1.0], [3.0], [4.75]])

    assert torch.allclose(output, expected)


def test_message_passing_empty_neighborhood():
    features = torch.randn(3, 4)
    adjacency = torch.zeros(3, 3)

    mp = MessagePassing()
    output = mp(features, adjacency)

    assert torch.allclose(output, features)


def test_message_function():
    features = torch.tensor([[1.0], [3.0]])

    adjacency = torch.tensor([
        [0., 1.],
        [0., 0.],
    ])

    mp = MessagePassing(
        message_fn=lambda target, source: source - target
    )

    output = mp(features, adjacency)

    # Node 1 receives (1 - 3) = -2.
    expected = torch.tensor([[1.0], [1.0]])

    assert torch.allclose(output, expected)

class MessageFunction(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 4)

    def forward(self, target, source):
        source = source.expand(
            -1, -1, target.shape[2], -1
        )
        return self.layer(source)


class UpdateFunction(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(8, 4)

    def forward(self, target, aggregated):
        return self.layer(
            torch.cat([target, aggregated], dim=-1)
        )


def test_message_passing_learnable():
    features = torch.randn(3, 4)
    adjacency = torch.ones(3, 3)

    message_fn = MessageFunction()
    update_fn = UpdateFunction()

    mp = MessagePassing(
        message_fn=message_fn,
        update_fn=update_fn,
    )

    output = mp(features, adjacency)


    loss = output.sum()
    loss.backward()

    # Both modules should receive gradients.
    assert message_fn.layer.weight.grad is not None
    assert message_fn.layer.bias.grad is not None

    assert update_fn.layer.weight.grad is not None
    assert update_fn.layer.bias.grad is not None

    # Both modules should be registered by MessagePassing.
    parameters = list(mp.parameters())

    assert len(parameters) > 0
    assert any(p is message_fn.layer.weight for p in parameters)
    assert any(p is update_fn.layer.weight for p in parameters)

def test_message_passing_invalid_aggregation():
    with pytest.raises(ValueError):
        MessagePassing(aggregation="invalid")


def test_message_passing_invalid_feature_shape():
    features = torch.randn(3, 4, 2, 1)
    adjacency = torch.eye(3)

    mp = MessagePassing()

    with pytest.raises(ValueError):
        mp(features, adjacency)


def test_message_passing_invalid_adjacency_shape():
    features = torch.randn(3, 4)
    adjacency = torch.randn(2, 2)

    mp = MessagePassing()

    with pytest.raises(ValueError):
        mp(features, adjacency)


def test_message_passing_negative_weights():
    features = torch.randn(3, 4)
    adjacency = -torch.ones(3, 3)

    mp = MessagePassing()

    with pytest.raises(ValueError):
        mp(features, adjacency)


def test_message_passing_invalid_batch_size():
    features = torch.randn(4, 3, 5)
    adjacency = torch.randn(2, 3, 3)

    mp = MessagePassing()

    with pytest.raises(ValueError):
        mp(features, adjacency)
