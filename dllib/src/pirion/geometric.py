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
         
    def __getitem__(self, index):
        """Return an element by index."""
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
        
    @staticmethod
    def _equal(a, b):
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            return torch.equal(a, b)

        result = a == b

        if isinstance(result, torch.Tensor):
            return result.all().item()

        return bool(result)
        
class Group(Set):
    """
    Represents a finite mathematical group.

    Parameters
    ----------
    points : collection
        Elements belonging to the group.

    binary_op : callable
        Binary operation combining two group elements.

    identity : object
        Identity element of the group.

    inverse : callable
        Function returning the inverse of a group element.
    """

    def __init__(self, points, binary_op, identity, inverse):
        super().__init__(points)

        self.binary_op = binary_op
        self.identity = identity
        self.inverse_op = inverse

    def contains(self, element):
        """Check whether an element belongs to the group."""
        return any(
            self._equal(element, point)
            for point in self.points
        )

    def combine(self, a, b):
        """Apply the group's binary operation."""
        if not self.contains(a) or not self.contains(b):
            raise ValueError("Both elements must belong to the group.")

        result = self.binary_op(a, b)

        if not self.contains(result):
            raise ValueError("Binary operation violates closure.")

        return result

    def inverse(self, element):
        """Return the inverse of a group element."""
        if not self.contains(element):
            raise ValueError("Element must belong to the group.")

        result = self.inverse_op(element)

        if not self.contains(result):
            raise ValueError("Inverse must belong to the group.")

        return result

    def is_valid(self):
        """
        Check whether the represented finite set and operations
        satisfy the group axioms.
        """
        points = list(self.points)

        # A group must be nonempty.
        if len(points) == 0:
            return False

        # A mathematical set cannot contain duplicate elements.
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                if self._equal(points[i], points[j]):
                    return False

        # Identity must belong to the group.
        if not self.contains(self.identity):
            return False

        # Check closure and associativity.
        for a in points:
            for b in points:
                try:
                    ab = self.binary_op(a, b)

                    if not self.contains(ab):
                        return False

                    for c in points:
                        left = self.binary_op(ab, c)
                        bc = self.binary_op(b, c)
                        right = self.binary_op(a, bc)

                        if not self._equal(left, right):
                            return False

                except (TypeError, ValueError, RuntimeError, IndexError):
                    return False

        # Check identity and inverses.
        for a in points:
            try:
                if not self._equal(
                    self.binary_op(a, self.identity), a
                ):
                    return False

                if not self._equal(
                    self.binary_op(self.identity, a), a
                ):
                    return False

                inv = self.inverse_op(a)

                if not self.contains(inv):
                    return False

                if not self._equal(self.binary_op(a, inv), self.identity):
                    return False

                if not self._equal(self.binary_op(inv, a), self.identity):
                    return False

            except (TypeError, ValueError, RuntimeError, IndexError):
                return False

        return True

class TopologicalSpace(Set):
    """
    Represents a space equipped with a neighborhood relation.

    Parameters
    ----------
    points : collection
        Points belonging to the space.

    neighborhood : callable
        Function defining the neighborhood of a point.
    """

    def __init__(self, points, neighborhood):
        super().__init__(points)
        self.neighborhood_fn = neighborhood

    def neighborhood(self, point):
        """Return the neighborhood of a point."""
        if not self.contains(point):
            raise ValueError("Point does not belong to the space.")

        return self.neighborhood_fn(point)

    def contains(self, point):
        """Check whether a point belongs to the space."""
        return any(
            self._equal(point, p)
            for p in self.points
        )

class Field:
    """
    Represents a mapping from a domain to a codomain.

    Supports pointwise arithmetic between fields and scalar values.
    """

    def __init__(self, domain, function, codomain=None):
        self.domain = domain
        self.function = function
        self.codomain = codomain

    def __call__(self, point):
        """Evaluate the field at a point."""
        if not self.domain_contains(point):
            raise ValueError("Point does not belong to the field domain.")

        return self.function(point)

    def domain_contains(self, point):
        """Check whether a point belongs to the domain."""
        for p in self.domain:
            if isinstance(point, torch.Tensor) and isinstance(p, torch.Tensor):
                if torch.equal(point, p):
                    return True
            else:
                result = point == p
                if isinstance(result, torch.Tensor):
                    result = result.all().item()
                if result:
                    return True

        return False

    def _same_domain(self, other):
        """Check whether two fields have compatible domains."""
        if len(self.domain) != len(other.domain):
            return False

        return all(
            other.domain_contains(point)
            for point in self.domain
        )

    def _binary_operation(self, other, operation):
        """Apply a binary operation pointwise."""
        if isinstance(other, Field):
            if not self._same_domain(other):
                raise ValueError("Fields must have compatible domains.")

            return Field(
                domain=self.domain,
                function=lambda x: operation(self(x), other(x)),
                codomain=self.codomain
                if self.codomain == other.codomain else None
            )

        return Field(
            domain=self.domain,
            function=lambda x: operation(self(x), other),
            codomain=None
        )

    def __add__(self, other):
        return self._binary_operation(other, lambda a, b: a + b)

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self._binary_operation(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return self._binary_operation(
            other, lambda a, b: b - a
        )

    def __mul__(self, other):
        return self._binary_operation(other, lambda a, b: a * b)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self._binary_operation(other, lambda a, b: a / b)

    def __rtruediv__(self, other):
        return self._binary_operation(
            other, lambda a, b: b / a
        )

    def __neg__(self):
        return Field(
            domain=self.domain,
            function=lambda x: -self(x),
            codomain=self.codomain
        )

    def map(self, function, codomain=None):
        """Apply a transformation to the field's output values."""
        return Field(
            domain=self.domain,
            function=lambda x: function(self(x)),
            codomain=codomain
        )

class Manifold(TopologicalSpace):
    """
    Represents an abstract geometric manifold.

    A manifold extends a topological space with a notion
    of local dimensionality.
    """

    def __init__(self, points, neighborhood, dimension):
        super().__init__(points, neighborhood)

        if not isinstance(dimension, int) or dimension < 1:
            raise ValueError("Dimension must be a positive integer.")

        self.dimension = dimension

class Signal:
    """
    Represents sampled data defined over a domain.

    The first dimension of `signals` corresponds to the points
    in the domain. Additional dimensions represent features,
    channels, or other values associated with each point.
    """

    def __init__(self, domain: TopologicalSpace, signals):
        self.domain = domain

        if isinstance(signals, torch.Tensor):
            if signals.ndim == 0:
                raise ValueError("Signals must have at least one dimension.")
        else:
            try:
                signals = list(signals)
            except TypeError:
                raise TypeError("Signals must be an iterable.")

        if len(signals) != len(domain):
            raise ValueError(
                "The number of signal values must match the number of domain points."
            )

        self.signals = signals

    def __len__(self):
        """Return the number of signal values."""
        return len(self.signals)

    def __getitem__(self, index):
        """Return the signal value at a given domain index."""
        return self.signals[index]

    def __iter__(self):
        """Iterate over signal values."""
        return iter(self.signals)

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

class TangentSpace(VectorSpace):
    """
    Represents the tangent space at a point on a manifold.

    A tangent space is a vector space whose elements represent
    possible directions of movement through the manifold.
    """

    def __init__(
        self,
        manifold: Manifold,
        point,
        shape,
        inner_product=None,
        points=None,
    ):
        if not manifold.contains(point):
            raise ValueError("Point must belong to the manifold.")

        if points is None:
            points = []
        elif not isinstance(points, torch.Tensor):
            try:
                points = list(points)
            except TypeError:
                raise TypeError("Points must be a tensor or an iterable.")

        super().__init__(
            points=points,
            shape=shape,
            inner_product=inner_product,
        )

        self.manifold = manifold
        self.point = point

        # Validate initial vectors.
        if isinstance(self.points, torch.Tensor):
            if (
                self.points.ndim != len(self.shape) + 1
                or tuple(self.points.shape[1:]) != tuple(self.shape)
            ):
                raise ValueError(
                    "Initial vectors do not match the tangent space shape."
                )
        else:
            for vector in self.points:
                self._validate_vector(vector)

    def _validate_vector(self, vector):
        if not isinstance(vector, torch.Tensor):
            raise TypeError("Tangent vectors must be tensors.")

        if tuple(vector.shape) != tuple(self.shape):
            raise ValueError("Vector shape does not match tangent space.")

    def add(self, vector):
        self._validate_vector(vector)

        if isinstance(self.points, torch.Tensor):
            if vector.device != self.points.device:
                raise ValueError("Vector and tangent space must share a device.")

            if vector.dtype != self.points.dtype:
                raise ValueError("Vector and tangent space must share a dtype.")

            self.points = torch.cat(
                (self.points, vector.unsqueeze(0)),
                dim=0,
            )
        else:
            self.points.append(vector)
            
class TensorField(Field):
    """
    Represents a tensor-valued field over a manifold.

    Assigns a tensor to each point of the manifold.
    """

    def __init__(self, manifold: Manifold, function):
        super().__init__(
            domain=manifold,
            function=function,
        )

        self.manifold = manifold

    def __call__(self, point):
        result = super().__call__(point)

        if not isinstance(result, torch.Tensor):
            raise TypeError("TensorField must return a torch.Tensor.")

        return result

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
        
    def sweep(
        self,
        neighborhood_size=None,
        direction="incoming",
        padding=True,
    ):
        if direction not in ("incoming", "outgoing"):
            raise ValueError(
                "Direction must be 'incoming' or 'outgoing'."
            )

        adjacency = self.adjacency

        if direction == "incoming":
            connections = adjacency.T
        else:
            connections = adjacency

        neighborhoods = [
            torch.nonzero(connections[i] != 0, as_tuple=True)[0].tolist()
            for i in range(self.num_vertices())
        ]

        if neighborhood_size is None:
            neighborhood_size = max(
                (len(neighbors) for neighbors in neighborhoods),
                default=0,
            )

        if not isinstance(neighborhood_size, int) or neighborhood_size < 0:
            raise ValueError(
                "neighborhood_size must be a nonnegative integer."
            )

        if any(len(neighbors) > neighborhood_size for neighbors in neighborhoods):
            raise ValueError(
                "A neighborhood exceeds the requested neighborhood_size."
            )

        if not padding and any(
            len(neighbors) != neighborhood_size
            for neighbors in neighborhoods
        ):
            raise ValueError(
                "All neighborhoods must have the requested size when padding=False."
            )

        indices = torch.zeros(
            (self.num_vertices(), neighborhood_size),
            dtype=torch.long,
            device=adjacency.device,
        )

        mask = torch.zeros(
            (self.num_vertices(), neighborhood_size),
            dtype=torch.bool,
            device=adjacency.device,
        )

        for i, neighbors in enumerate(neighborhoods):
            count = len(neighbors)

            if count:
                indices[i, :count] = torch.tensor(
                    neighbors,
                    dtype=torch.long,
                    device=adjacency.device,
                )
                mask[i, :count] = True

        return indices, mask
