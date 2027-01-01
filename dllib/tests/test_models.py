import pytest
import torch

from src.pirion.models import DeepSet


@pytest.fixture
def model():
    return DeepSet(embedding_size=4)


@pytest.fixture
def data():
    return torch.randn(8, 4)


def test_deepset_construction(model):
    assert isinstance(model, torch.nn.Module)
    assert isinstance(model.layer, torch.nn.Linear)
    assert model.layer.in_features == 4
    assert model.layer.out_features == 4


def test_deepset_forward(model, data):
    output = model(data)

    assert isinstance(output, torch.Tensor)
    assert output.shape == (8, 4)


def test_deepset_forward_single_element(model):
    data = torch.randn(1, 4)

    output = model(data)

    assert output.shape == (1, 4)


def test_deepset_forward_preserves_set_size(model):
    data = torch.randn(12, 4)

    output = model(data)

    assert output.shape[0] == len(data)


def test_deepset_forward_with_set(model, data):
    from src.pirion.geometric import Set

    output = model(Set(data))

    assert output.shape == (8, 4)


def test_deepset_gradients(model, data):
    output = model(data)
    loss = output.sum()

    loss.backward()

    assert model.layer.weight.grad is not None
    assert model.layer.bias.grad is not None


def test_deepset_optimizer_step(model, data):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    initial_weight = model.layer.weight.detach().clone()

    output = model(data)
    loss = output.square().mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    assert not torch.equal(initial_weight, model.layer.weight)


def test_deepset_rejects_incorrect_input_shape(model):
    data = torch.randn(8, 6)

    with pytest.raises(RuntimeError):
        model(data)
