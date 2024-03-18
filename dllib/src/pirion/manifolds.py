from collections.abc import Callable
from typing import Iterable
from geometric import Group

class Manifold(Group):
    def __init__(self, data: Iterable, neighbourhood: Callable, bound):
        super().__init__(data, neighbourhood, bound)

class Grid(Manifold):
    def __init__(self, data: Iterable, neighbourhood: Callable, bound):
        super().__init__(data, neighbourhood, bound)

class Line(Manifold):
    pass

class Sphere(Manifold):
    pass

class Torus(Manifold):
    pass
