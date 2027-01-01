import torch
from collections.abc import Callable
from collections.abc import Iterable

import torch


class Set:
    """
    An ordered computational representation of an unordered collection.

    The underlying representation preserves element order for practical
    computation, but the collection is conceptually unordered.

    Duplicate elements are permitted.
    """

    def __init__(self, points):
        self.points = points

    def get(self, index):
        """Return the element at the given index."""
        return self.points[index]

    def __len__(self):
        """Return the number of elements."""
        return len(self.points)

    def __iter__(self):
        """Iterate over the elements."""
        return iter(self.points)

    def permute(self):
        """
        Return a new Set with randomly permuted elements.

        The original collection remains unchanged.
        """
        indices = torch.randperm(len(self)).tolist()

        if isinstance(self.points, torch.Tensor):
            indices = torch.tensor(indices, device=self.points.device)
            return Set(self.points[indices])

        return Set([self.points[i] for i in indices])

    def map(self, function):
        """
        Apply a function to every element and return a new Set.

        Tensor inputs are passed to the function as a whole,
        allowing vectorized operations.
        """
        if isinstance(self.points, torch.Tensor):
            return Set(function(self.points))

        return Set([function(point) for point in self.points])
    
class Group:
    '''
        Group implementation
        ____________________
        - Custom invariant
        - Binary operation does NOT necessarily follow group constraints: identity, association and inverse
        '''
    def __init__(self, data: Iterable, binary_op: Callable, invariant: Callable):
        self.points = data
        self.binary_op = binary_op
        self.invariant_func = lambda x: invariant(x)

    def op(self, a, b):
        return self.binary_op(a, b)

    def invariant(self):
        return self.invariant_func(self.points)    

    def apply_invariant(self):
        self.points = self.invariant()

    def get(self, i):
        return self.points[i]
    
    def __len__(self) -> int:
        return len(self.points)

class TopologicalSpace(Set):
    '''
        Topological Space implementation
        ________________________________
        - Neighbourhood axioms are NOT enforced
        - Can be used as a domain if 'bound' tuple interpreted as open-set is provided
    '''
    def __init__(self, data: Iterable, neighbourhood: Callable, bound: tuple=None):        
        self.points = data
        self.bound = bound
        self.neighbourhood = lambda x: neighbourhood(x, self.points, self.in_domain)
        self.invariant = None

    def in_domain(self, point_index) -> bool:
        return point_index > self.bound[0] and point_index < self.bound[1]

class Field:
    ...

class Manifold:
    ...

class TensorField:
    ...

class TangentSpace:
    ...

class Signal:
    '''Denotes signals over domain'''   
    def __init__(self, domain: TopologicalSpace, signals: Iterable):
        self.domain = domain
        self.signals = signals

class VectorSpace(Set):
    def __init__(self, points, shape, inner_product=None):
        super().__init__(points)
        self.shape = shape
        self.inner_product = inner_product

    def new_vec(self, torch_func=torch.randn, **kwargs):
        return torch_func(*self.shape, **kwargs)

    def inner(self, a, b):
        if self.inner_product is None:
            raise ValueError("No inner product has been defined.")

        return torch.sum(self.inner_product(a, b))

    def norm(self, vector):
        return torch.sqrt(self.inner(vector, vector))

class Graph(Set):
    '''Adds the matrix of node connectivity to the set information'''
    def __init__(self, vertices, edges, directed=False):
        super().__init__(vertices)
        self.edges = torch.sparse_coo_tensor(edges.T, [1 for _ in range(len(edges))], (len(vertices), len(vertices))).to_dense()
        if not directed:
            connections = torch.triu(self.edges)
            self.edges = connections + connections.T.fill_diagonal_(0)
