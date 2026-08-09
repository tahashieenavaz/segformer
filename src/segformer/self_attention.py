import torch
from einops import rearrange


class SelfAttention(torch.nn.Module):
    def __init__(self, dimension: int, heads: int, reduction: int):
        super().__init__()
        self.heads = heads
        self.scale = (dimension // heads) ** -0.5

        self.to_q = torch.nn.Conv2d(dimension, dimension, 1, bias=False)
        self.to_kv = torch.nn.Conv2d(
            dimension,
            dimension * 2,
            reduction,
            stride=reduction,
            bias=False,
        )
        self.to_out = torch.nn.Conv2d(dimension, dimension, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]

        q = self.to_q(x)
        k, v = self.to_kv(x).chunk(2, dimension=1)

        q, k, v = [
            rearrange(t, "b (h c) x y -> (b h) (x y) c", h=self.heads)
            for t in (q, k, v)
        ]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dimension=-1)
        out = attn @ v

        out = rearrange(out, "(b h) (x y) c -> b (h c) x y", h=self.heads, x=h, y=w)
        return self.to_out(out)
