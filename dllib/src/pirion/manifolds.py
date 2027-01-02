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

import torch

class Grid(Manifold):
    def __init__(self, points, shape):
        height, width = shape

        if height < 1 or width < 1:
            raise ValueError("Grid dimensions must be positive.")

        if len(points) != height * width:
            raise ValueError("Number of points must match grid dimensions.")

        self.height = height
        self.width = width

        super().__init__(
            points=points,
            neighborhood=self._neighborhood,
            dimension=2,
        )

    def _point_at(self, row, col):
        return self.points[row * self.width + col]

    def _neighborhood(self, point):
        index = next(
            (
                i for i, p in enumerate(self.points)
                if self._equal(p, point)
            ),
            None,
        )

        if index is None:
            raise ValueError("Point does not belong to the grid.")

        row, col = divmod(index, self.width)

        neighbors = []

        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue

                r, c = row + dr, col + dc

                if 0 <= r < self.height and 0 <= c < self.width:
                    neighbors.append(self._point_at(r, c))

        return neighbors

    def sweep(self, kernel_size, padding=True):
        if (
            not isinstance(kernel_size, (tuple, list))
            or len(kernel_size) != 2
            or any(
                not isinstance(k, int)
                or isinstance(k, bool)
                or k < 1
                for k in kernel_size
            )
        ):
            raise ValueError(
                "kernel_size must contain two positive integers."
            )

        kh, kw = kernel_size

        indices = []
        masks = []

        top = (kh - 1) // 2
        left = (kw - 1) // 2

        for row in range(self.height):
            for col in range(self.width):
                window = []
                mask = []

                for i in range(kh):
                    for j in range(kw):
                        r = row + i - top
                        c = col + j - left

                        valid = (
                            0 <= r < self.height
                            and 0 <= c < self.width
                        )

                        if valid:
                            window.append(r * self.width + c)
                        else:
                            window.append(0)

                        mask.append(valid)

                indices.append(window)
                masks.append(mask)

        indices = torch.tensor(
            indices, dtype=torch.long
        ).reshape(-1, kh * kw)

        masks = torch.tensor(
            masks, dtype=torch.bool
        ).reshape(-1, kh * kw)

        if padding:
            return indices, masks

        valid_windows = masks.all(dim=1)

        return indices[valid_windows]

class Sphere(Manifold):
    pass


class Torus(Manifold):
    pass
