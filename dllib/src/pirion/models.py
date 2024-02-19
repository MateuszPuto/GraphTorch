import torch
from src.pirion.geometric import Set

class DeepSet:
    def __init__(self, embedding_size):
        self.layer = torch.nn.Linear(in_features=embedding_size, out_features=embedding_size)

    def fill_data(self, data):
        self.set = Set(data)

    def forward(self):
        d = [self.layer(self.set.get(i)) for i in range(self.set.size)]
        return torch.stack(d)

    def backward(self):
        ...

class FeedForward:
    pass

class GraphNet:
    pass

class ConvolutionalNet:
    pass

class Transformer:
    pass