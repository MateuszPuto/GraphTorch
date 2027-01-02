from collections.abc import Callable
from typing import Iterable

import torch

from .geometric import TopologicalSpace


class Manifold(TopologicalSpace):
    def __init__(self, data: Iterable, neighbourhood: Callable, bound):
        super().__init__(data, neighbourhood)
        self.bound = bound

from .geometric import Manifold

class Line(Manifold):
    def __init__(self, points):
        super().__init__(
            points=points,
            neighborhood=self._neighborhood,
            dimension=1,
        )

    def _neighborhood(self, point):
        index = next(
            (
                i for i, p in enumerate(self.points)
                if self._equal(p, point)
            ),
            None,
        )

        if index is None:
            raise ValueError("Point does not belong to the line.")

        start = max(0, index - 1)
        end = min(len(self.points), index + 2)

        return [
            self.points[i]
            for i in range(start, end)
            if i != index
        ]

class Line(Manifold):
    def __init__(self, points):
        super().__init__(
            points=points,
            neighborhood=self._neighborhood,
            dimension=1,
        )

    def _neighborhood(self, point):
        index = next(
            (
                i for i, p in enumerate(self.points)
                if self._equal(p, point)
            ),
            None,
        )

        if index is None:
            raise ValueError("Point does not belong to the line.")

        start = max(0, index - 1)
        end = min(len(self.points), index + 2)

        return [
            self.points[i]
            for i in range(start, end)
            if i != index
        ]

    def sweep(self, neighborhood_size, padding=True):
        if (
            not isinstance(neighborhood_size, int)
            or isinstance(neighborhood_size, bool)
            or neighborhood_size < 1
        ):
            raise ValueError("neighborhood_size must be a positive integer.")

        n = len(self.points)
        k = neighborhood_size

        if padding:
            indices = []
            mask = []

            left = (k - 1) // 2

            for i in range(n):
                window = []
                valid = []

                for j in range(k):
                    index = i + j - left

                    if 0 <= index < n:
                        window.append(index)
                        valid.append(True)
                    else:
                        window.append(0)
                        valid.append(False)

                indices.append(window)
                mask.append(valid)

            indices = torch.tensor(
                indices, dtype=torch.long
            ).reshape(-1, k)

            mask = torch.tensor(
                mask, dtype=torch.bool
            ).reshape(-1, k)

            return indices, mask

        indices = [
            list(range(i, i + k))
            for i in range(max(0, n - k + 1))
        ]

        return torch.tensor(
            indices, dtype=torch.long
        ).reshape(-1, k)
class Grid(Manifold):
    pass


class Sphere(Manifold):
    pass


class Torus(Manifold):
    pass
