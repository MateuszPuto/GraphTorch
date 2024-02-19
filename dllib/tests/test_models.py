import torch
from src.pirion.models import DeepSet

def prepare_deepset():
    deepset = DeepSet(256)
    deepset.fill_data([torch.rand(256) for _ in range(10)])

    return deepset

def test_deepset():
    deepset = prepare_deepset()

    assert deepset.forward().shape == torch.Size([10, 256])
