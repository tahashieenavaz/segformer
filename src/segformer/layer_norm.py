import torch


class LayerNorm(torch.nn.Module):
    def __init__(self, dimension: int, epsilon: float = pow(10, -6)):
        super().__init__()
        self.epsilon = epsilon
        self.g = torch.nn.Parameter(torch.ones(1, dimension, 1, 1))
        self.bias = torch.nn.Parameter(torch.zeros(1, dimension, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.var(dim=1, keepdim=True, unbiased=False)
        mean = x.mean(dim=1, keepdim=True)
        return (x - mean) / (variance.sqrt() + self.epsilon) * self.g + self.bias
