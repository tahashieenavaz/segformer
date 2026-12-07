# Segformer

A human-readable implementation of SegFormer. 

<div align="center">
    <img src="./art/arch.png" />
</div>


## Usage

```py
from segformer import Segformer

model = Segformer(
    dimensions = (32, 64, 160, 256, 512),
    heads = (1, 2, 5, 8, 16),
    expansions = (8, 8, 4, 4, 2),
    reductions = (8, 4, 2, 1, 1),
    num_layers = (2, 2, 2, 2, 5),
    channels = 3,
    decoder_dimension = 256,
    num_classes = 4,
)

images = torch.randn(2, 3, 224, 224)

segmented = model(images)

segmented.shape # torch.Size([2, 4, 56, 56])
```

## Installation

Use PyPI:

```bash
pip install segformer
```

## Reference

```bibtex
@misc{2105.15203,
    Title = {SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers},
    Author = {Enze Xie and Wenhai Wang and Zhiding Yu and Anima Anandkumar and Jose M. Alvarez and Ping Luo},
    Year = {2021},
    Eprint = {arXiv:2105.15203},
}
```