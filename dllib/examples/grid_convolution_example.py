import torch
import torch.nn.functional as F

from pirion.manifolds import Grid
from pirion.operators import Convolution


# Create a 5x5 grid representing an image.
height, width = 5, 5

grid = Grid(
    points=torch.arange(height * width),
    shape=(height, width),
)

# One input feature per grid point (grayscale image).
image = torch.randn(height * width, 1)

# Learnable 3x3 convolution.
conv = Convolution(
    in_features=1,
    out_features=1,
    kernel_size=(3, 3),
)

# Forward pass.
output = conv(image, grid)

print("Input shape:", image.shape)
print("Output shape:", output.shape)

# Train the convolution to reproduce a target image.
target = torch.zeros_like(output)

optimizer = torch.optim.Adam(conv.parameters(), lr=1e-2)

for step in range(100):
    optimizer.zero_grad()

    output = conv(image, grid)
    loss = F.mse_loss(output, target)

    loss.backward()
    optimizer.step()

    if (step + 1) % 20 == 0:
        print(f"Step {step + 1}, loss: {loss.item():.6f}")

print("Training complete.")
