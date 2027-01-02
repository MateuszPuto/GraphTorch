import math
import torch
import torch.nn as nn


class MessagePassing(nn.Module):
    """
    Dense message-passing operator.

    Adjacency convention:
        adjacency[i, j] represents an edge from node i to node j.

    Features:
        [N, F]    - single structure
        [B, N, F] - batch of structures

    Adjacency:
        [N, N]    - shared structure
        [B, N, N] - individual structures

    Nonzero adjacency entries represent connections.
    Adjacency values determine message weights.

    Aggregation is performed over incoming messages.
    Self-loops are controlled exclusively by adjacency.
    """

    def __init__(
        self,
        message_fn=None,
        update_fn=None,
        aggregation="sum",
    ):
        super().__init__()

        if aggregation not in ("sum", "mean", "max"):
            raise ValueError(
                "Aggregation must be 'sum', 'mean', or 'max'."
            )

        self.message_fn = message_fn
        self.update_fn = update_fn
        self.aggregation = aggregation

    def forward(self, features, adjacency):
        if not isinstance(features, torch.Tensor):
            raise TypeError("Features must be a torch.Tensor.")

        if not isinstance(adjacency, torch.Tensor):
            raise TypeError("Adjacency must be a torch.Tensor.")

        if features.ndim not in (2, 3):
            raise ValueError(
                "Features must have shape [N, F] or [B, N, F]."
            )

        if not features.is_floating_point():
            raise TypeError("Features must have a floating-point dtype.")

        if adjacency.ndim not in (2, 3):
            raise ValueError(
                "Adjacency must have shape [N, N] or [B, N, N]."
            )

        unbatched = features.ndim == 2

        if unbatched:
            features = features.unsqueeze(0)

        if adjacency.ndim == 2:
            adjacency = adjacency.unsqueeze(0)

        batch_size, num_nodes, _ = features.shape

        if adjacency.shape[-2:] != (num_nodes, num_nodes):
            raise ValueError(
                "Adjacency dimensions must match the number of nodes."
            )

        if adjacency.shape[0] not in (1, batch_size):
            raise ValueError(
                "Adjacency batch dimension must be 1 or match features."
            )

        adjacency = adjacency.to(
            device=features.device,
            dtype=features.dtype,
        )

        if not torch.isfinite(adjacency).all():
            raise ValueError("Adjacency must contain finite values.")

        if (adjacency < 0).any():
            raise ValueError(
                "Adjacency weights must be nonnegative."
            )

        adjacency = adjacency.expand(batch_size, -1, -1)

        # Pairwise source and target representations.
        #
        # A[i, j] represents i -> j.
        # Therefore, source is node i and target is node j.

        source = features.unsqueeze(2)  # [B, N, 1, F]
        target = features.unsqueeze(1)  # [B, 1, N, F]

        # Construct messages.
        if self.message_fn is None:
            messages = source.expand(
                -1, num_nodes, num_nodes, -1
            )
        else:
            messages = self.message_fn(target, source)

        if not isinstance(messages, torch.Tensor):
            raise TypeError("message_fn must return a tensor.")

        if messages.ndim != 4 or messages.shape[:3] != (
            batch_size,
            num_nodes,
            num_nodes,
        ):
            raise ValueError(
                "message_fn must return a tensor shaped "
                "[B, N, N, F_message]."
            )

        if messages.device != features.device:
            raise ValueError(
                "Messages and features must share a device."
            )

        # Apply adjacency weights.
        weights = adjacency.unsqueeze(-1)
        mask = weights > 0

        weighted_messages = messages * weights

        # Aggregate incoming messages.
        # Dimension 1 corresponds to source nodes i.
        if self.aggregation == "sum":
            aggregated = weighted_messages.sum(dim=1)

        elif self.aggregation == "mean":
            numerator = weighted_messages.sum(dim=1)

            denominator = weights.sum(dim=1).clamp_min(
                torch.finfo(features.dtype).eps
            )

            aggregated = numerator / denominator

        else:  # max
            masked_messages = weighted_messages.masked_fill(
                ~mask,
                float("-inf"),
            )

            aggregated = masked_messages.max(dim=1).values

            # Nodes without incoming messages receive zero.
            aggregated = aggregated.masked_fill(
                ~mask.any(dim=1),
                0,
            )

        # Update node representations.
        if self.update_fn is None:
            if aggregated.shape != features.shape:
                raise ValueError(
                    "Default residual update requires aggregated "
                    "messages to have the same shape as features."
                )

            output = features + aggregated

        else:
            output = self.update_fn(features, aggregated)

        if not isinstance(output, torch.Tensor):
            raise TypeError("update_fn must return a tensor.")

        if output.shape[:2] != features.shape[:2]:
            raise ValueError(
                "update_fn must preserve batch and node dimensions."
            )

        return output.squeeze(0) if unbatched else output
        
class Attention(nn.Module):
    """
    Multi-head scaled dot-product attention.

    Features:
        [N, F]    - single structure
        [B, N, F] - batch of structures

    Adjacency:
        [N, N]    - shared connectivity
        [B, N, N] - individual connectivity

    Adjacency convention:
        adjacency[i, j] != 0 means an edge from i to j.

    Adjacency values determine connectivity only.
    Their magnitudes do not influence attention scores.

    Nodes with no incoming connections receive zero output.
    """

    def __init__(self, embedding_size, num_heads=1):
        super().__init__()

        if not isinstance(embedding_size, int) or embedding_size < 1:
            raise ValueError("embedding_size must be a positive integer.")

        if not isinstance(num_heads, int) or num_heads < 1:
            raise ValueError("num_heads must be a positive integer.")

        if embedding_size % num_heads != 0:
            raise ValueError(
                "embedding_size must be divisible by num_heads."
            )

        self.embedding_size = embedding_size
        self.num_heads = num_heads
        self.head_dim = embedding_size // num_heads

        self.query = nn.Linear(embedding_size, embedding_size)
        self.key = nn.Linear(embedding_size, embedding_size)
        self.value = nn.Linear(embedding_size, embedding_size)

        self.output = nn.Linear(embedding_size, embedding_size)

    def forward(self, features, adjacency=None):
        if not isinstance(features, torch.Tensor):
            raise TypeError("Features must be a torch.Tensor.")

        if features.ndim not in (2, 3):
            raise ValueError(
                "Features must have shape [N, F] or [B, N, F]."
            )

        if not features.is_floating_point():
            raise TypeError("Features must have a floating-point dtype.")

        if features.shape[-1] != self.embedding_size:
            raise ValueError(
                "Feature dimension must match embedding_size."
            )

        unbatched = features.ndim == 2

        if unbatched:
            features = features.unsqueeze(0)

        batch_size, num_nodes, _ = features.shape

        # Project queries, keys and values.
        def split_heads(tensor):
            return tensor.reshape(
                batch_size,
                num_nodes,
                self.num_heads,
                self.head_dim,
            ).transpose(1, 2)

        queries = split_heads(self.query(features))
        keys = split_heads(self.key(features))
        values = split_heads(self.value(features))

        # Scaled dot-product attention.
        scores = torch.matmul(
            queries,
            keys.transpose(-2, -1),
        ) / (self.head_dim ** 0.5)

        if adjacency is not None:
            if not isinstance(adjacency, torch.Tensor):
                raise TypeError("Adjacency must be a torch.Tensor.")

            if adjacency.ndim not in (2, 3):
                raise ValueError(
                    "Adjacency must have shape [N, N] or [B, N, N]."
                )

            if adjacency.shape[-2:] != (num_nodes, num_nodes):
                raise ValueError(
                    "Adjacency dimensions must match the number of nodes."
                )

            if adjacency.ndim == 2:
                adjacency = adjacency.unsqueeze(0)

            if adjacency.shape[0] not in (1, batch_size):
                raise ValueError(
                    "Adjacency batch dimension must be 1 or match features."
                )

            adjacency = adjacency.to(device=features.device)

            if not torch.isfinite(adjacency).all():
                raise ValueError("Adjacency must contain finite values.")

            if (adjacency < 0).any():
                raise ValueError(
                    "Adjacency weights must be nonnegative."
                )

            adjacency = adjacency.expand(batch_size, -1, -1)

            # A[i, j] means i -> j.
            # Attention scores are indexed [target, source],
            # so transpose adjacency to obtain the correct mask.
            mask = adjacency.transpose(-2, -1).unsqueeze(1) != 0

            scores = scores.masked_fill(~mask, float("-inf"))

            # Avoid NaNs for nodes without incoming connections.
            has_neighbors = mask.any(dim=-1, keepdim=True)
            scores = scores.masked_fill(~has_neighbors, 0)

        # Normalize over source nodes.
        weights = torch.softmax(scores, dim=-1)

        if adjacency is not None:
            weights = weights.masked_fill(~mask, 0)

        # Aggregate values.
        attended = torch.matmul(weights, values)

        # Merge attention heads.
        attended = attended.transpose(1, 2).reshape(
            batch_size,
            num_nodes,
            self.embedding_size,
        )

        output = self.output(attended)

        # Ensure nodes without incoming connections receive zero.
        if adjacency is not None:
            has_neighbors = mask.any(dim=-1).any(dim=1).squeeze(1)
            output = output.masked_fill(
                ~has_neighbors.unsqueeze(-1),
                0,
            )

        return output.squeeze(0) if unbatched else output


class Convolution(nn.Module):
    """
    Position-dependent convolution over an ordered domain.

    The domain provides ordered neighborhoods through sweep().
    Each neighborhood position has its own learnable weight matrix.
    """

    def __init__(self, in_features, out_features, kernel_size):
        super().__init__()

        if isinstance(kernel_size, int) and not isinstance(kernel_size, bool):
            kernel_size = (kernel_size,)
        elif isinstance(kernel_size, (tuple, list)):
            kernel_size = tuple(kernel_size)
        else:
            raise ValueError("Invalid kernel_size.")

        if (
            not kernel_size
            or any(
                not isinstance(k, int)
                or isinstance(k, bool)
                or k < 1
                for k in kernel_size
            )
        ):
            raise ValueError("Kernel dimensions must be positive integers.")

        if in_features < 1 or out_features < 1:
            raise ValueError("Feature dimensions must be positive.")

        self.in_features = in_features
        self.out_features = out_features
        self.kernel_size = (
            kernel_size[0] if len(kernel_size) == 1 else kernel_size
        )
        self.kernel_positions = math.prod(kernel_size)

        self.weight = nn.Parameter(
            torch.empty(
                self.kernel_positions,
                in_features,
                out_features,
            )
        )

        self.bias = nn.Parameter(torch.empty(out_features))

        self.reset_parameters()

    def reset_parameters(self):
        bound = 1 / (
            self.kernel_positions * self.in_features
        ) ** 0.5

        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, features, domain, stride=1):
        if not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
            raise ValueError("stride must be a positive integer.")

        if features.ndim not in (2, 3):
            raise ValueError(
                "Features must have shape [N, F] or [B, N, F]."
            )

        if features.shape[-1] != self.in_features:
            raise ValueError("Incorrect input feature dimension.")

        if isinstance(self.kernel_size, tuple):
            result = domain.sweep(
                kernel_size=self.kernel_size,
                padding=True,
            )
        else:
            result = domain.sweep(
                neighborhood_size=self.kernel_size,
                padding=True,
            )

        if isinstance(result, tuple):
            indices, mask = result
        else:
            indices = result
            mask = None

        if (
            not isinstance(indices, torch.Tensor)
            or indices.ndim != 2
            or indices.shape[1] != self.kernel_positions
        ):
            raise ValueError("Invalid neighborhood indices shape.")

        if mask is not None:
            if mask.shape != indices.shape:
                raise ValueError("Neighborhood mask must match indices shape.")

            mask = mask[::stride].to(
                device=features.device,
                dtype=features.dtype,
            )

        indices = indices[::stride].to(
            device=features.device,
            dtype=torch.long,
        )

        if indices.numel() and (
            indices.min() < 0 or indices.max() >= features.shape[-2]
        ):
            raise ValueError("Neighborhood indices are out of bounds.")

        if features.ndim == 2:
            neighborhoods = features[indices]

            if mask is not None:
                neighborhoods = neighborhoods * mask.unsqueeze(-1)

            output = torch.einsum(
                "nki,kio->no",
                neighborhoods,
                self.weight,
            )

        else:
            neighborhoods = features[:, indices, :]

            if mask is not None:
                neighborhoods = neighborhoods * mask[None, :, :, None]

            output = torch.einsum(
                "bnki,kio->bno",
                neighborhoods,
                self.weight,
            )

        return output + self.bias
