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
        
def attention(manifold: Manifold):
    pass

def convolution(manifold: Manifold):
    pass
