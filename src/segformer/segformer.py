import torch
from segformer.typing import IterableIntegers
from .mix_transformer_encoder import MixTransformerEncoder


class Segformer(torch.nn.Module):
    def __init__(
        self,
        dimensions: IterableIntegers = (32, 64, 160, 256, 512),
        heads: IterableIntegers = (1, 2, 5, 8, 16),
        expansions: IterableIntegers = (8, 8, 4, 4, 2),
        reductions: IterableIntegers = (8, 4, 2, 1, 1),
        num_layers: IterableIntegers = (2, 2, 2, 2, 5),
        channels: int = 3,
        decoder_dimension: int = 256,
        num_classes: int = 4,
    ):
        super().__init__()
        self.mit = MixTransformerEncoder(
            channels, dimensions, heads, expansions, reductions, num_layers
        )

        self.to_fused = torch.nn.ModuleList(
            [
                torch.nn.Sequential(
                    torch.nn.Conv2d(dim, decoder_dimension, 1),
                    torch.nn.Upsample(scale_factor=2**i),
                )
                for i, dim in enumerate(dimensions)
            ]
        )

        self.to_segmentation = torch.nn.Sequential(
            torch.nn.Conv2d(len(dimensions) * decoder_dimension, decoder_dimension, 1),
            torch.nn.Conv2d(decoder_dimension, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layer_outputs = self.mit(x)
        fused = [
            upsample(output) for output, upsample in zip(layer_outputs, self.to_fused)
        ]
        fused = torch.cat(fused, dim=1)
        return self.to_segmentation(fused)
