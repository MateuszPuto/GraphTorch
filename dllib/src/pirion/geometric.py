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

import torch


class Graph(Set):
    """
    Represents a graph with feature-based vertices and dense adjacency.

    Parameters
    ----------
    vertices : torch.Tensor
        Vertex feature matrix of shape (num_vertices, num_features).

    adjacency : torch.Tensor
        Dense adjacency matrix of shape (num_vertices, num_vertices).
        Nonzero entries represent edges. Supports weighted edges and
        self-loops.

    directed : bool
        Whether the graph is directed. This is descriptive metadata;
        adjacency symmetry is not enforced.
    """

    def __init__(self, vertices, adjacency, directed=False):
        super().__init__(vertices)

        if not isinstance(vertices, torch.Tensor):
            raise TypeError("Vertices must be a PyTorch tensor.")

        if vertices.ndim != 2:
            raise ValueError(
                "Vertices must have shape (num_vertices, num_features)."
            )

        if not isinstance(adjacency, torch.Tensor):
            raise TypeError("Adjacency must be a PyTorch tensor.")

        if adjacency.layout != torch.strided:
            raise ValueError("Adjacency must be a dense tensor.")

        num_vertices = vertices.shape[0]

        if adjacency.shape != (num_vertices, num_vertices):
            raise ValueError(
                "Adjacency must have shape "
                "(num_vertices, num_vertices)."
            )

        if adjacency.device != vertices.device:
            raise ValueError(
                "Vertices and adjacency must be on the same device."
            )

        self.vertices = vertices
        self.adjacency = adjacency
        self.directed = directed

    def num_vertices(self):
        """Return the number of vertices."""
        return self.vertices.shape[0]

    def num_edges(self):
        """
        Return the number of edges.

        Directed graphs count each nonzero adjacency entry.
        Undirected graphs count each connected vertex pair once,
        including self-loops.
        """
        edges = self.adjacency != 0

        if self.directed:
            return torch.count_nonzero(edges).item()

        edges = edges | edges.T
        edges = torch.triu(edges)

        return torch.count_nonzero(edges).item()

    def neighbors(self, vertex, direction="out"):
        """
        Return the indices of neighboring vertices.

        direction:
            "out": vertices connected from the given vertex.
            "in": vertices connected to the given vertex.
        """
        if not 0 <= vertex < self.num_vertices():
            raise IndexError("Vertex index out of range.")

        if direction == "out":
            return torch.nonzero(
                self.adjacency[vertex] != 0,
                as_tuple=True
            )[0]

        if direction == "in":
            return torch.nonzero(
                self.adjacency[:, vertex] != 0,
                as_tuple=True
            )[0]

        raise ValueError("Direction must be 'in' or 'out'.")

    def degree(self, vertex, direction="out", weighted=False):
        """
        Return the degree of a vertex.

        If weighted=False, count incident edges.
        If weighted=True, sum their adjacency weights.
        """
        if not 0 <= vertex < self.num_vertices():
            raise IndexError("Vertex index out of range.")

        if direction == "out":
            values = self.adjacency[vertex]
        elif direction == "in":
            values = self.adjacency[:, vertex]
        else:
            raise ValueError("Direction must be 'in' or 'out'.")

        if weighted:
            return values.sum()

        return torch.count_nonzero(values).item()

    def degrees(self, direction="out", weighted=False):
        """Return the degrees of all vertices."""
        if direction == "out":
            values = self.adjacency
        elif direction == "in":
            values = self.adjacency.T
        else:
            raise ValueError("Direction must be 'in' or 'out'.")

        if weighted:
            return values.sum(dim=1)

        return torch.count_nonzero(values, dim=1)

    def has_edge(self, source, target):
        """Check whether an edge exists between two vertices."""
        if not 0 <= source < self.num_vertices():
            raise IndexError("Source vertex index out of range.")

        if not 0 <= target < self.num_vertices():
            raise IndexError("Target vertex index out of range.")

        return (self.adjacency[source, target] != 0).item()

    def add_edge(self, source, target, weight=1.0):
        """Add or update an edge with the specified weight."""
        if not 0 <= source < self.num_vertices():
            raise IndexError("Source vertex index out of range.")

        if not 0 <= target < self.num_vertices():
            raise IndexError("Target vertex index out of range.")

        self.adjacency[source, target] = weight

    def remove_edge(self, source, target):
        """Remove an edge."""
        if not 0 <= source < self.num_vertices():
            raise IndexError("Source vertex index out of range.")

        if not 0 <= target < self.num_vertices():
            raise IndexError("Target vertex index out of range.")

        self.adjacency[source, target] = 0

    def permute(self):
        """
        Return a new graph with randomly permuted vertices.

        Both adjacency dimensions are permuted consistently,
        preserving the graph's connectivity.
        """
        indices = torch.randperm(
            self.num_vertices(),
            device=self.vertices.device
        )

        vertices = self.vertices[indices]
        adjacency = self.adjacency[indices][:, indices]

        return Graph(
            vertices,
            adjacency,
            directed=self.directed
        )
