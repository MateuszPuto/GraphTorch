import torch
from collections.abc import Callable
from collections.abc import Iterable
import abc

class TopologicalSpace:
    '''Abstract class used for implementing topological spaces using the neighbourhood definition'''
    def __init__(self, points: Iterable, neighbourhood: Callable):
        self.points = points
        self.bound = None
        self.neighbourhood = lambda x: neighbourhood(x, self.points, self.bound)

class Domain(TopologicalSpace):
    '''Abstract class used for implementing domains on topological spaces'''
    def __init__(self, points: Iterable, neighbourhood: Callable, bound):
        super().__init__(points, neighbourhood)
        self.bound = bound

class Group(Domain):
    '''Domain with added structure of a group'''
    def __init__(self, points: Iterable, neighbourhood: Callable, bound):
        super().__init__(points, neighbourhood, bound)

    @abc.abstractmethod
    def invariant(self):
        ...

    def apply_invariant(self):
        self.points = self.invariant(self.points)

class Signal:
    '''Class used for denoting signals on a domain'''
    def __init__(self, domain: Domain, signals: Iterable):
        self.domain = domain
        self.signals = signals

class VectorSpace:
    '''Class used for implementing vector spaces'''
    def __init__(self, shape, inner_product):
        self.shape = shape
        self.inner_product = inner_product

    def new_vec(self, torch_func):
        return torch_func(*self.shape)
    
    def inner(self, vector, vector2):
        return self.inner_product(vector, vector2).sum()
    
    def norm(self, vector):
        return torch.sqrt(self.inner(vector, vector))

class Set(Group):
    '''Set implementation with permutation invariant'''
    def __init__(self, data: Iterable):
        self.size = len(data)

        def unit_neighbourhood(i, points, bound):
            if i < bound:
                return points[i]
            else:
                return None
    
        super().__init__(data, unit_neighbourhood, self.size)

    def invariant(self):
        indices = torch.randperm(self.size)
            
        return self.points[indices]

    def get(self, i):
        return self.neighbourhood(i)
    
    def __len__(self) -> int:
        return self.size

class Graph(Set):
    def __init__(self, vertices, edges, directed=False):
        super().__init__(vertices)
        self.edges = torch.sparse_coo_tensor(edges.T, [1 for _ in range(len(edges))], (len(vertices), len(vertices))).to_dense()
        if not directed:
            connections = torch.triu(self.edges)
            self.edges = connections + connections.T.fill_diagonal_(0)