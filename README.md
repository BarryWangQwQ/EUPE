# EUPE

Single-file [Efficient Universal Perception Encoder](https://arxiv.org/abs/2603.22387) backbone. Official [`facebookresearch/eupe`](https://github.com/facebookresearch/eupe) API, PyTorch as the only dependency.

Drop [`eupe.py`](eupe.py) into a project and import it — no need to clone the original repository or touch `sys.path`. Module and argument names match the official implementation, so official checkpoints load as-is and outputs are bit-identical.

## Install

```bash
pip install torch
```

`torchvision` is optional and only needed for `make_transform`. For tensors already in `[0, 1]`, use `normalize_images`.

```python
import torch
from eupe import eupe_convnext_tiny, create_eupe, pad_to_multiple

model = eupe_convnext_tiny(weights="EUPE-ConvNeXt-T.pt").eval()
# or: model = create_eupe("eupe_convnext_tiny", weights="EUPE-ConvNeXt-T.pt").eval()

x = torch.randn(1, 3, 512, 512)
feats = model.get_pyramid(x)
model.pyramid_channels(), model.pyramid_strides()
# ([96, 192, 384, 768], [4, 8, 16, 32])
```

Weights accept a local path, an HTTP(S) URL, or an in-memory `state_dict`. Common wrappers (`state_dict` / `model` / `teacher`) and prefixes (`module.` / `backbone.`) are stripped automatically; distillation heads are ignored.

## Models

Weights: [huggingface.co/collections/facebook/eupe](https://huggingface.co/collections/facebook/eupe/)

| Factory | Architecture | Params | Weights |
|---|---|---:|---|
| `eupe_vitt16` | ViT-T/16, RoPE | 6M | [EUPE-ViT-T](https://huggingface.co/facebook/EUPE-ViT-T/) |
| `eupe_vits16` | ViT-S/16, RoPE | 21M | [EUPE-ViT-S](https://huggingface.co/facebook/EUPE-ViT-S/) |
| `eupe_vitb16` | ViT-B/16, RoPE | 86M | [EUPE-ViT-B](https://huggingface.co/facebook/EUPE-ViT-B/) |
| `eupe_convnext_tiny` | ConvNeXt-T | 29M | [EUPE-ConvNeXt-T](https://huggingface.co/facebook/EUPE-ConvNeXt-T/) |
| `eupe_convnext_small` | ConvNeXt-S | 50M | [EUPE-ConvNeXt-S](https://huggingface.co/facebook/EUPE-ConvNeXt-S/) |
| `eupe_convnext_base` | ConvNeXt-B | 89M | [EUPE-ConvNeXt-B](https://huggingface.co/facebook/EUPE-ConvNeXt-B/) |

ViT uses RoPE and has no learnable absolute position embedding, so any input divisible by `patch_size` (16) works without interpolation. ConvNeXt is a 4-stage pyramid at stride 4 / 8 / 16 / 32.

## Downstream API

ViT and ConvNeXt share these names and signatures, so the backbone can be swapped without touching the head:

```python
get_pyramid(x, layers=None) -> List[(B, C, H, W)]
pyramid_channels(layers=None) -> List[int]
pyramid_strides(layers=None) -> List[int]
forward_features(x) -> Dict[str, Tensor]   # CLS / patch tokens, official key names
```

- **ConvNeXt** `get_pyramid` returns native-resolution stage maps, not normalized. `layers=None` is stages `(0, 1, 2, 3)`; an int means the last *n* stages.
- **ViT** `get_pyramid` returns the last 4 blocks by default. All layers share spatial resolution (`stride=patch_size`), so this is one resolution at different semantic depths.

```python
from eupe import eupe_vitb16

vit = eupe_vitb16(weights="EUPE-ViT-B.pt").eval()
tokens = vit.forward_features(x)
tokens["x_norm_clstoken"]      # (B, D)
tokens["x_norm_patchtokens"]   # (B, HW, D)
tokens["x_storage_tokens"]     # (B, 4, D)
```

Input height and width must be divisible by `patch_size` (ViT) or 32 (ConvNeXt). Otherwise downsampling introduces rounding errors. Pad odd sizes first:

```python
x, (h, w) = pad_to_multiple(x, 32)
feats = model.get_pyramid(x)
# crop each map back with the original h / w and that map's stride
```

## Preprocessing

Official ImageNet eval transform (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`):

```python
from eupe import make_transform, normalize_images

transform = make_transform(resize_size=256)   # needs torchvision
x = normalize_images(x)                       # (B, C, H, W) already in [0, 1]
```

## License

This file is a consolidation of [facebookresearch/eupe](https://github.com/facebookresearch/eupe) and is distributed under the same [FAIR Noncommercial Research License](LICENSE.md). Commercial use is not permitted.

## Citation

```bibtex
@misc{zhu2026eupe,
  title={Efficient Universal Perception Encoder},
  author={Zhu, Chenchen and Suri, Saksham and Jose, Cijo and Oquab, Maxime
          and Szafraniec, Marc and Wen, Wei and Xiong, Yunyang and Labatut, Patrick
          and Bojanowski, Piotr and Krishnamoorthi, Raghuraman and Chandra, Vikas},
  year={2026},
  eprint={2603.22387},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2603.22387},
}
```
