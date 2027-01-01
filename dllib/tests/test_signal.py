import pytest
import torch

from src.pirion.geometric import Set, TopologicalSpace, Signal


@pytest.fixture
def domain():
    points = torch.arange(5, dtype=torch.float32)

    return TopologicalSpace(
        points=points,
        neighborhood=lambda x: []
    )


@pytest.fixture
def signal(domain):
    return Signal(
        domain,
        torch.tensor([1., 2., 3., 4., 5.])
    )


# --------------------------------------------------
# Construction
# --------------------------------------------------

def test_signal_construction(domain):
    values = torch.tensor([1., 2., 3., 4., 5.])

    signal = Signal(domain, values)

    assert signal.domain is domain
    assert signal.signals is values


def test_signal_rejects_scalar_tensor(domain):
    with pytest.raises(ValueError):
        Signal(domain, torch.tensor(1.0))


def test_signal_rejects_non_iterable(domain):
    with pytest.raises(TypeError):
        Signal(domain, 42)


def test_signal_rejects_mismatched_domain_size(domain):
    values = torch.tensor([1., 2., 3.])

    with pytest.raises(ValueError):
        Signal(domain, values)


# --------------------------------------------------
# Length and indexing
# --------------------------------------------------

def test_signal_length(signal):
    assert len(signal) == 5


def test_signal_indexing(signal):
    assert signal[0].item() == 1.
    assert signal[2].item() == 3.
    assert signal[4].item() == 5.


def test_signal_negative_indexing(signal):
    assert signal[-1].item() == 5.


def test_signal_out_of_range_indexing(signal):
    with pytest.raises(IndexError):
        signal[5]


# --------------------------------------------------
# Iteration
# --------------------------------------------------

def test_signal_iteration(signal):
    values = list(signal)

    assert len(values) == 5
    assert torch.equal(
        torch.stack(values),
        signal.signals
    )


# --------------------------------------------------
# Tensor representations
# --------------------------------------------------

def test_signal_preserves_tensor_representation(domain):
    values = torch.randn(5, 3)

    signal = Signal(domain, values)

    assert isinstance(signal.signals, torch.Tensor)
    assert signal.signals is values
    assert signal.signals.shape == (5, 3)


def test_multichannel_signal(domain):
    values = torch.randn(5, 3)

    signal = Signal(domain, values)

    assert torch.equal(signal[0], values[0])
    assert torch.equal(signal[3], values[3])


def test_image_like_signal():
    points = torch.arange(28 * 28)

    domain = TopologicalSpace(
        points=points,
        neighborhood=lambda x: []
    )

    image = torch.randn(784, 3)

    signal = Signal(domain, image)

    assert signal.signals.shape == (784, 3)


# --------------------------------------------------
# Non-tensor representations
# --------------------------------------------------

def test_signal_with_list(domain):
    values = [1, 2, 3, 4, 5]

    signal = Signal(domain, values)

    assert signal.signals == values
    assert signal[2] == 3


def test_signal_with_tuple(domain):
    values = (1, 2, 3, 4, 5)

    signal = Signal(domain, values)

    assert signal.signals == list(values)


# --------------------------------------------------
# Domain association
# --------------------------------------------------

def test_signal_retains_domain_reference(signal, domain):
    assert signal.domain is domain


def test_signal_values_follow_domain_order(domain):
    values = torch.tensor([10., 20., 30., 40., 50.])

    signal = Signal(domain, values)

    for i in range(len(domain)):
        assert signal[i].item() == (i + 1) * 10
