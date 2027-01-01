import torch
from src.pirion.geometric import Set


class DeepSet(torch.nn.Module):
    def __init__(self, embedding_size):
        super().__init__()

        self.layer = torch.nn.Linear(
            in_features=embedding_size,
            out_features=embedding_size,
        )

    def forward(self, data):
        data = Set(data)

        embeddings = [
            self.layer(data.get(i))
            for i in range(len(data))
        ]

        return torch.stack(embeddings)


class FeedForward(torch.nn.Module):
    pass


class GraphNet(torch.nn.Module):
    pass


class ConvolutionalNet(torch.nn.Module):
    pass


class Transformer(torch.nn.Module):
    pass
