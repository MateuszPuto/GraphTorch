import pytest
import torch

from src.pirion.geometric import Manifold, Field, TensorField


@pytest.fixture
def manifold():
    points = torch.tensor([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ])

    return Manifold(
        points=points,
        neighborhood=lambda point: [],
        dimension=2,
    )


@pytest.fixture
def tensor_field(manifold):
    return TensorField(
        manifold=manifold,
        function=lambda point: torch.tensor([
            point[0] + point[1],
            point[0] - point[1],
        ]),
    )


# Construction

def test_tensor_field_construction(manifold):
    function = lambda point: torch.tensor([point[0], point[1]])

    field = TensorField(manifold, function)

    assert field.manifold is manifold
    assert field.domain is manifold
    assert field.function is function
    assert isinstance(field, Field)


# Evaluation

def test_tensor_field_evaluation(tensor_field):
    result = tensor_field(torch.tensor([1.0, 1.0]))

    expected = torch.tensor([2.0, 0.0])

    assert torch.equal(result, expected)


def test_tensor_field_evaluation_at_multiple_points(tensor_field):
    points = [
        torch.tensor([0.0, 0.0]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 1.0]),
        torch.tensor([1.0, 1.0]),
    ]

    results = [tensor_field(point) for point in points]

    expected = [
        torch.tensor([0.0, 0.0]),
        torch.tensor([1.0, 1.0]),
        torch.tensor([1.0, -1.0]),
        torch.tensor([2.0, 0.0]),
    ]

    for result, target in zip(results, expected):
        assert torch.equal(result, target)


# Output validation

def test_tensor_field_rejects_non_tensor_output(manifold):
    field = TensorField(
        manifold=manifold,
        function=lambda point: [point[0], point[1]],
    )

    with pytest.raises(TypeError):
        field(torch.tensor([0.0, 0.0]))


def test_tensor_field_rejects_scalar_output(manifold):
    field = TensorField(
        manifold=manifold,
        function=lambda point: 1.0,
    )

    with pytest.raises(TypeError):
        field(torch.tensor([0.0, 0.0]))


def test_tensor_field_accepts_scalar_tensor_output(manifold):
    field = TensorField(
        manifold=manifold,
        function=lambda point: torch.tensor(1.0),
    )

    result = field(torch.tensor([0.0, 0.0]))

    assert isinstance(result, torch.Tensor)
    assert result.ndim == 0


def test_tensor_field_accepts_higher_order_tensor(manifold):
    field = TensorField(
        manifold=manifold,
        function=lambda point: torch.eye(2),
    )

    result = field(torch.tensor([0.0, 0.0]))

    assert result.shape == (2, 2)


# Domain validation

def test_tensor_field_rejects_point_outside_manifold(tensor_field):
    with pytest.raises(ValueError):
        tensor_field(torch.tensor([5.0, 5.0]))


# Inherited Field operations

def test_tensor_field_map(tensor_field):
    transformed = tensor_field.map(lambda tensor: tensor * 2)

    result = transformed(torch.tensor([1.0, 0.0]))

    assert torch.equal(result, torch.tensor([2.0, 2.0]))


def test_tensor_field_addition(tensor_field, manifold):
    other = TensorField(
        manifold=manifold,
        function=lambda point: torch.ones(2),
    )

    combined = tensor_field + other

    result = combined(torch.tensor([1.0, 0.0]))

    assert torch.equal(result, torch.tensor([2.0, 2.0]))


def test_tensor_field_scalar_multiplication(tensor_field):
    scaled = tensor_field * 3

    result = scaled(torch.tensor([1.0, 0.0]))

    assert torch.equal(result, torch.tensor([3.0, 3.0]))


def test_tensor_field_preserves_field_arithmetic(tensor_field):
    negated = -tensor_field

    result = negated(torch.tensor([1.0, 0.0]))

    assert torch.equal(result, torch.tensor([-1.0, -1.0]))
