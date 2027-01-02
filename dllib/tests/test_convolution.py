import pytest
import torch

from pirion.operators import Convolution


class OrderedDomain:
    def __init__(self, indices, mask=None):
        self.indices = indices
        self.mask = mask

    def sweep(self, neighborhood_size, padding=True):
        if self.mask is None:
            return self.indices
        return self.indices, self.mask


@pytest.fixture
def convolution():
    return Convolution(
        in_features=1,
        out_features=1,
        kernel_size=3,
    )


def test_convolution_output_shape(convolution):
    features = torch.randn(4, 1)

    domain = OrderedDomain(
        torch.tensor([
            [0, 1, 2],
            [1, 2, 3],
        ])
    )

    output = convolution(features, domain)

    assert output.shape == (2, 1)


def test_convolution_position_dependent_weights():
    conv = Convolution(1, 1, 3)

    with torch.no_grad():
        conv.weight[:, 0, 0] = torch.tensor([1., 10., 100.])
        conv.bias.zero_()

    features = torch.tensor([[1.], [2.], [3.], [4.]])

    domain = OrderedDomain(
        torch.tensor([
            [0, 1, 2],
            [1, 2, 3],
        ])
    )

    output = conv(features, domain)

    expected = torch.tensor([[321.], [432.]])

    assert torch.allclose(output, expected)


def test_convolution_stride(convolution):
    features = torch.randn(6, 1)

    domain = OrderedDomain(
        torch.tensor([
            [0, 1, 2],
            [1, 2, 3],
            [2, 3, 4],
            [3, 4, 5],
        ])
    )

    output = convolution(features, domain, stride=2)

    assert output.shape == (2, 1)


def test_convolution_batched_input(convolution):
    features = torch.randn(5, 4, 1)

    domain = OrderedDomain(
        torch.tensor([
            [0, 1, 2],
            [1, 2, 3],
        ])
    )

    output = convolution(features, domain)

    assert output.shape == (5, 2, 1)


def test_convolution_without_mask(convolution):
    features = torch.tensor([
        [1.],
        [2.],
    ])

    domain = OrderedDomain(
        torch.tensor([[0, 0, 1]])
    )

    output = convolution(features, domain)

    assert output.shape == (1, 1)


def test_convolution_with_mask():
    conv = Convolution(1, 1, 3)

    with torch.no_grad():
        conv.weight[:, 0, 0] = torch.tensor([100., 10., 1.])
        conv.bias.zero_()

    features = torch.tensor([[5.], [7.]])

    domain = OrderedDomain(
        indices=torch.tensor([[0, 0, 1]]),
        mask=torch.tensor([[False, True, True]]),
    )

    output = conv(features, domain)

    expected = torch.tensor([[57.]])

    assert torch.allclose(output, expected)


def test_convolution_gradient():
    conv = Convolution(2, 3, 3)

    features = torch.randn(4, 2, requires_grad=True)

    domain = OrderedDomain(
        torch.tensor([
            [0, 1, 2],
            [1, 2, 3],
        ])
    )

    output = conv(features, domain)
    loss = output.sum()
    loss.backward()

    assert features.grad is not None
    assert conv.weight.grad is not None
    assert conv.bias.grad is not None


def test_convolution_invalid_feature_dimensions(convolution):
    features = torch.randn(4)

    domain = OrderedDomain(torch.tensor([[0, 1, 2]]))

    with pytest.raises(ValueError):
        convolution(features, domain)


def test_convolution_invalid_feature_size(convolution):
    features = torch.randn(4, 2)

    domain = OrderedDomain(torch.tensor([[0, 1, 2]]))

    with pytest.raises(ValueError):
        convolution(features, domain)


def test_convolution_invalid_stride(convolution):
    features = torch.randn(4, 1)

    domain = OrderedDomain(torch.tensor([[0, 1, 2]]))

    with pytest.raises(ValueError):
        convolution(features, domain, stride=0)


def test_convolution_invalid_indices(convolution):
    features = torch.randn(4, 1)

    domain = OrderedDomain(torch.tensor([[0, 1, 5]]))

    with pytest.raises(ValueError):
        convolution(features, domain)


def test_convolution_negative_indices(convolution):
    features = torch.randn(4, 1)

    domain = OrderedDomain(torch.tensor([[-1, 1, 2]]))

    with pytest.raises(ValueError):
        convolution(features, domain)


def test_convolution_invalid_mask_shape(convolution):
    features = torch.randn(4, 1)

    domain = OrderedDomain(
        indices=torch.tensor([[0, 1, 2]]),
        mask=torch.tensor([[True, False]]),
    )

    with pytest.raises(ValueError):
        convolution(features, domain)
