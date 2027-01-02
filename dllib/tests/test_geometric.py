import torch
from pirion.geometric import Set, VectorSpace, TopologicalSpace, Graph

def prepare_set():
    set = Set([[1, 1], [2, 1], [3, 4]])

    return set

def test_set():
    set = prepare_set()

    assert set.get(1) == [2, 1]

def prepare_vec_space():
    return VectorSpace(
        points=[],
        shape=(3, 3),
        inner_product=lambda a, b: a * b,
    )

def test_vec_space():
    vec_space = prepare_vec_space()
    vec = vec_space.new_vec(torch.ones)

    assert torch.isclose(vec_space.norm(vec), torch.tensor(3.0))
