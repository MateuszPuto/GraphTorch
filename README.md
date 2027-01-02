# GraphTorch
Geometric deep learning, Graph neural network library

### Simple example DeepSet

```python
import torch

from pirion.models import DeepSet


model = DeepSet(embedding_size=4)
data = torch.randn(8, 4)

# Forward pass
output = model(data)
print("Output:", output.shape)

# Training
target = torch.zeros_like(output)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

optimizer.zero_grad()
loss = torch.nn.functional.mse_loss(output, target)
loss.backward()
optimizer.step()

print("Loss:", loss.item())
```
