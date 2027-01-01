import pytest
import torch

from src.pirion.geometric import Manifold, TangentSpace, VectorSpace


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
def tangent_space(manifold):
    return TangentSpace(
        manifold=manifold,
        point=torch.tensor([0.0, 0.0]),
        shape=(2,),
    )


# Construction

def test_tangent_space_construction(manifold):
    point = torch.tensor([0.0, 0.0])

    tangent_space = TangentSpace(
        manifold=manifold,
        point=point,
        shape=(2,),
    )

    assert tangent_space.manifold is manifold
    assert torch.equal(tangent_space.point, point)
    assert tangent_space.shape == (2,)
    assert len(tangent_space) == 0


def test_tangent_space_is_vector_space(tangent_space):
    assert isinstance(tangent_space, VectorSpace)


def test_tangent_space_with_initial_vectors(manifold):
    point = torch.tensor([0.0, 0.0])
    vectors = [
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 1.0]),
    ]

    tangent_space = TangentSpace(
        manifold=manifold,
        point=point,
        shape=(2,),
        points=vectors,
    )

    assert len(tangent_space) == 2
    assert torch.equal(tangent_space[0], vectors[0])
    assert torch.equal(tangent_space[1], vectors[1])


def test_tangent_space_rejects_point_outside_manifold(manifold):
    with pytest.raises(ValueError):
        TangentSpace(
            manifold=manifold,
            point=torch.tensor([5.0, 5.0]),
            shape=(2,),
        )


# Adding tangent vectors

def test_add_vector(tangent_space):
    vector = torch.tensor([1.0, 2.0])

    tangent_space.add(vector)

    assert len(tangent_space) == 1
    assert torch.equal(tangent_space[0], vector)


def test_add_multiple_vectors(tangent_space):
    vectors = [
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 1.0]),
        torch.tensor([1.0, 1.0]),
    ]

    for vector in vectors:
        tangent_space.add(vector)

    assert len(tangent_space) == 3

    for i, vector in enumerate(vectors):
        assert torch.equal(tangent_space[i], vector)


def test_add_vector_rejects_non_tensor(tangent_space):
    with pytest.raises(TypeError):
        tangent_space.add([1.0, 2.0])


@pytest.mark.parametrize("vector", [
    torch.tensor([1.0]),
    torch.tensor([1.0, 2.0, 3.0]),
    torch.tensor([[1.0, 2.0]]),
])
def test_add_vector_rejects_incorrect_shape(tangent_space, vector):
    with pytest.raises(ValueError):
        tangent_space.add(vector)


# Vector-space operations

def test_new_vec(tangent_space):
    vector = tangent_space.new_vec()

    assert vector.shape == (2,)
    assert isinstance(vector, torch.Tensor)


def test_new_vec_with_custom_function(tangent_space):
    vector = tangent_space.new_vec(torch.ones)

    assert torch.equal(vector, torch.ones(2))


def test_inner_product(manifold):
    tangent_space = TangentSpace(
        manifold=manifold,
        point=torch.tensor([0.0, 0.0]),
        shape=(2,),
        inner_product=lambda a, b: torch.dot(a, b),
    )

    a = torch.tensor([1.0, 2.0])
    b = torch.tensor([3.0, 4.0])

    assert torch.isclose(tangent_space.inner(a, b), torch.tensor(11.0))


def test_norm(manifold):
    tangent_space = TangentSpace(
        manifold=manifold,
        point=torch.tensor([0.0, 0.0]),
        shape=(2,),
        inner_product=lambda a, b: torch.dot(a, b),
    )

    vector = torch.tensor([3.0, 4.0])

    assert torch.isclose(tangent_space.norm(vector), torch.tensor(5.0))


def test_inner_without_inner_product(tangent_space):
    with pytest.raises(ValueError):
        tangent_space.inner(
            torch.tensor([1.0, 0.0]),
            torch.tensor([0.0, 1.0]),
        )


# Tensor-backed storage

def test_tangent_space_tensor_storage(manifold):
    vectors = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
    ])

    space = TangentSpace(
        manifold=manifold,
        point=manifold[0],
        shape=(2,),
        points=vectors,
    )

    assert isinstance(space.points, torch.Tensor)
    assert torch.equal(space.points, vectors)


def test_tangent_space_rejects_invalid_tensor_storage(manifold):
    vectors = torch.randn(3, 4)

    with pytest.raises(ValueError):
        TangentSpace(
            manifold=manifold,
            point=manifold[0],
            shape=(2,),
            points=vectors,
        )


def test_tangent_space_add_tensor_vector(manifold):
    vectors = torch.tensor([[1.0, 0.0]])

    space = TangentSpace(
        manifold=manifold,
        point=manifold[0],
        shape=(2,),
        points=vectors,
    )

    new_vector = torch.tensor([0.0, 1.0])
    space.add(new_vector)

    expected = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
    ])

    assert isinstance(space.points, torch.Tensor)
    assert torch.equal(space.points, expected)


def test_tangent_space_tensor_storage_rejects_wrong_dtype(manifold):
    vectors = torch.tensor([[1.0, 0.0]], dtype=torch.float32)

    space = TangentSpace(
        manifold=manifold,
        point=manifold[0],
        shape=(2,),
        points=vectors,
    )

    with pytest.raises(ValueError):
        space.add(torch.tensor([0, 1], dtype=torch.int64))


def test_tangent_space_tensor_storage_rejects_wrong_device(manifold):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")

    vectors = torch.tensor([[1.0, 0.0]])

    space = TangentSpace(
        manifold=manifold,
        point=manifold[0],
        shape=(2,),
        points=vectors,
    )

    with pytest.raises(ValueError):
        space.add(torch.tensor([0.0, 1.0], device="cuda"))


# List-backed storage

def test_tangent_space_list_storage(manifold):
    vectors = [
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 1.0]),
    ]

    space = TangentSpace(
        manifold=manifold,
        point=manifold[0],
        shape=(2,),
        points=vectors,
    )

    assert isinstance(space.points, list)
    assert len(space.points) == 2


def test_tangent_space_add_list_vector(manifold):
    space = TangentSpace(
        manifold=manifold,
        point=manifold[0],
        shape=(2,),
        points=[],
    )

    vector = torch.tensor([1.0, 0.0])
    space.add(vector)

    assert len(space.points) == 1
    assert torch.equal(space.points[0], vector)


def test_tangent_space_rejects_invalid_initial_list_vector(manifold):
    vectors = [
        torch.tensor([1.0, 0.0]),
        torch.tensor([1.0, 2.0, 3.0]),
    ]

    with pytest.raises(ValueError):
        TangentSpace(
            manifold=manifold,
            point=manifold[0],
            shape=(2,),
            points=vectors,
        )


def test_tangent_space_rejects_non_tensor_initial_vector(manifold):
    with pytest.raises(TypeError):
        TangentSpace(
            manifold=manifold,
            point=manifold[0],
            shape=(2,),
            points=[[1.0, 0.0]],
        )


def test_tangent_space_converts_tuple_storage_to_list(manifold):
    vectors = (
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 1.0]),
    )

    space = TangentSpace(
        manifold=manifold,
        point=manifold[0],
        shape=(2,),
        points=vectors,
    )

    assert isinstance(space.points, list)
    assert len(space.points) == 2
