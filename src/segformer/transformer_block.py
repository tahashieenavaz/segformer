import torch
from .layer_norm import LayerNorm
from .mix_feed_forward import MixFeedForward
from .self_attention import SelfAttention


class TransformerBlock(torch.nn.Module):
    def __init__(self, dimension: int, heads: int, expansion: int, reduction: int):
        super().__init__()
        self.abel = LayerNorm(dimension)
        self.cain = LayerNorm(dimension)
        self.attention = SelfAttention(dimension, heads, reduction)
        self.feed_forward = MixFeedForward(dimension, expansion)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attention(self.abel(x)) + x
        x = self.feed_forward(self.cain(x)) + x
        return x
