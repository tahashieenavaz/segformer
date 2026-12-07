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