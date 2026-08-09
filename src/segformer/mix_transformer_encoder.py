import torch
from segformer.typing import IterableIntegers
from .transformer_block import TransformerBlock


class MixTransformerEncoder(torch.nn.Module):
    def __init__(
        self,
        channels: int,
        dimensions: IterableIntegers,
        heads: IterableIntegers,
        expansions: IterableIntegers,
        reductions: IterableIntegers,
        num_layers: IterableIntegers,
    ):
        super().__init__()
        num_stages = len(dimensions)

        # stage 1 gets (7, 4, 3), all subsequent stages get (3, 2, 1)
        stage_kernel_stride_pad = [(7, 4, 3)] + [(3, 2, 1)] * (num_stages - 1)

        dimensions = [channels] + list(dimensions)
        self.stages = torch.nn.ModuleList([])

        for i in range(num_stages):
            dim_in, dim_out = dimensions[i], dimensions[i + 1]
            k, s, p = stage_kernel_stride_pad[i]

            patch_embed = torch.nn.Conv2d(
                dim_in, dim_out, kernel_size=k, stride=s, padding=p
            )

            layers = torch.nn.ModuleList(
                [
                    TransformerBlock(dim_out, heads[i], expansions[i], reductions[i])
                    for _ in range(num_layers[i])
                ]
            )

            self.stages.append(torch.nn.ModuleList([patch_embed, layers]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layer_outputs = []
        for patch_embed, layers in self.stages:
            x = patch_embed(x)
            for layer in layers:
                x = layer(x)
            layer_outputs.append(x)
        return layer_outputs
