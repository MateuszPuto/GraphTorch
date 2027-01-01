import pytest
import torch

from src.pirion.geometric import Set, Field


@pytest.fixture
def domain():
    return Set([0, 1, 2, 3])


@pytest.fixture
def fields(domain):
    f = Field(domain, lambda x: x ** 2)
    g = Field(domain, lambda x: 2 * x)

    return f, g


# --------------------------------------------------
# Basic behavior
# --------------------------------------------------

def test_field_evaluation(domain):
    f = Field(domain, lambda x: x ** 2)

    assert f(2) == 4


def test_field_rejects_point_outside_domain(domain):
    f = Field(domain, lambda x: x ** 2)

    with pytest.raises(ValueError):
        f(10)


def test_field_codomain(domain):
    f = Field(domain, lambda x: x ** 2, codomain="R")

    assert f.codomain == "R"


# --------------------------------------------------
# Addition
# --------------------------------------------------

def test_field_addition(fields):
    f, g = fields
    h = f + g

    assert h(2) == 8
    assert h(3) == 15


def test_field_reverse_addition(fields):
    f, _ = fields

    assert (5 + f)(2) == 9


# --------------------------------------------------
# Subtraction
# --------------------------------------------------

def test_field_subtraction(fields):
    f, g = fields
    h = f - g

    assert h(3) == 3


def test_field_reverse_subtraction(fields):
    f, _ = fields

    assert (10 - f)(2) == 6


# --------------------------------------------------
# Multiplication
# --------------------------------------------------

def test_field_multiplication(fields):
    f, g = fields
    h = f * g

    assert h(3) == 54


def test_field_reverse_multiplication(fields):
    f, _ = fields

    assert (3 * f)(2) == 12


# --------------------------------------------------
# Division
# --------------------------------------------------

def test_field_division(fields):
    f, g = fields
    h = f / g

    assert h(2) == 1


def test_field_reverse_division(fields):
    f, _ = fields

    assert (16 / f)(2) == 4


# --------------------------------------------------
# Unary operations
# --------------------------------------------------

def test_field_negation(fields):
    f, _ = fields

    assert (-f)(3) == -9


# --------------------------------------------------
# Domain compatibility
# --------------------------------------------------

def test_fields_with_compatible_domains():
    domain_a = Set([0, 1, 2])
    domain_b = Set([2, 1, 0])

    f = Field(domain_a, lambda x: x)
    g = Field(domain_b, lambda x: x * 2)

    h = f + g

    assert h(2) == 6


def test_fields_with_incompatible_domains():
    f = Field(Set([0, 1, 2]), lambda x: x)
    g = Field(Set([0, 1, 3]), lambda x: x)

    with pytest.raises(ValueError):
        _ = f + g


# --------------------------------------------------
# Mapping
# --------------------------------------------------

def test_field_map(fields):
    f, _ = fields
    h = f.map(lambda x: torch.sqrt(torch.tensor(float(x))))

    assert torch.isclose(h(2), torch.tensor(2.0))

def test_field_map_preserves_domain(fields):
    f, _ = fields
    h = f.map(lambda x: x + 1)

    assert h.domain is f.domain


# --------------------------------------------------
# Tensor-valued fields
# --------------------------------------------------

def test_tensor_valued_field():
    domain = Set(torch.arange(3, dtype=torch.float32))

    f = Field(domain, lambda x: torch.stack([x, x ** 2]))
    g = Field(domain, lambda x: torch.stack([2 * x, 3 * x]))

    h = f + g

    expected = torch.tensor([6.0, 10.0])

    assert torch.allclose(h(torch.tensor(2.0)), expected)


# --------------------------------------------------
# Lazy evaluation
# --------------------------------------------------

def test_field_arithmetic_is_lazy(domain):
    calls = []

    f = Field(domain, lambda x: calls.append(x) or x ** 2)
    g = f + 1

    assert len(calls) == 0

    result = g(2)

    assert result == 5
    assert len(calls) > 0
