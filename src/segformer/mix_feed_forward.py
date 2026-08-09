import torch


class MixFeedForward(torch.nn.Module):
    def __init__(self, dimension: int, expansion_factor: int):
        super().__init__()
        hidden_dimension = dimension * expansion_factor
        self.stream = torch.nn.Sequential(
            torch.nn.Conv2d(dimension, hidden_dimension, kernel_size=1),
            torch.nn.Conv2d(
                hidden_dimension,
                hidden_dimension,
                kernel_size=3,
                padding=1,
                groups=hidden_dimension,
            ),
            torch.nn.Conv2d(hidden_dimension, hidden_dimension, kernel_size=1),
            torch.nn.GELU(),
            torch.nn.Conv2d(hidden_dimension, dimension, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stream(x)
