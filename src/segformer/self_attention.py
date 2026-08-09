import torch
from einops import rearrange


class SelfAttention(torch.nn.Module):
    def __init__(self, dim, heads, reduction_ratio):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5

        self.to_q = torch.nn.Conv2d(dim, dim, 1, bias=False)
        self.to_kv = torch.nn.Conv2d(
            dim, dim * 2, reduction_ratio, stride=reduction_ratio, bias=False
        )
        self.to_out = torch.nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x):
        h, w = x.shape[-2:]

        q = self.to_q(x)
        k, v = self.to_kv(x).chunk(2, dim=1)

        # Flatten spatial dimensions and split into heads
        q, k, v = [
            rearrange(t, "b (h c) x y -> (b h) (x y) c", h=self.heads)
            for t in (q, k, v)
        ]

        # Native batched matrix multiplication instead of einsum
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = attn @ v

        out = rearrange(out, "(b h) (x y) c -> b (h c) x y", h=self.heads, x=h, y=w)
        return self.to_out(out)
