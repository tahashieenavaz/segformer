# Segformer

A human-readable implementation of SegFormer. 

<div align="center">
    <img src="./art/arch.png" />
</div>


## Usage

```py
from segformer import Segformer

model = Segformer()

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