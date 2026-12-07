import torch
import torch.nn.functional as F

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
            [torch.nn.Conv2d(dim, decoder_dimension, 1) for dim in dimensions]
        )

        self.to_segmentation = torch.nn.Sequential(
            torch.nn.Conv2d(
                len(dimensions) * decoder_dimension,
                decoder_dimension,
                1,
            ),
            torch.nn.Conv2d(decoder_dimension, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layer_outputs = self.mit(x)

        target_size = layer_outputs[0].shape[2:]

        fused = []

        for output, projection in zip(layer_outputs, self.to_fused):
            output = projection(output)

            output = F.interpolate(
                output,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )

            fused.append(output)

        fused = torch.cat(fused, dim=1)

        return self.to_segmentation(fused)
