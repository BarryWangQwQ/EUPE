# EUPE

[![License: FAIR NC](https://img.shields.io/badge/license-FAIR%20Noncommercial-blue.svg)](LICENSE.md)
![Dependencies: torch only](https://img.shields.io/badge/dependencies-torch%20only-2A9D8F.svg)
![Single file](https://img.shields.io/badge/eupe.py-single%20file-3D5A80.svg)
![Bit-identical](https://img.shields.io/badge/vs%20official-bit--identical-success.svg)

Single-file [Efficient Universal Perception Encoder](https://arxiv.org/abs/2603.22387) backbone. Official [`facebookresearch/eupe`](https://github.com/facebookresearch/eupe) API, PyTorch as the only dependency.

Drop [`eupe.py`](eupe.py) into a project and import it — no need to clone the original repository or touch `sys.path`. Module and argument names match the official implementation, so official checkpoints load as-is and outputs are bit-identical.

![EUPE architecture: two interchangeable backbones behind one downstream API](assets/architecture.png)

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

- **ConvNeXt** `get_pyramid` returns native-resolution stage maps, not normalized. `layers=None` is stages `(0, 1, 2, 3)`; an int means the last *n* stages (`1 <= n <= 4`). Only the requested depth is computed: `layers=[0, 1]` stops after stage 1 and never runs stages 2 and 3.
- **ViT** `get_pyramid` returns the last 4 blocks by default. All layers share spatial resolution (`stride=patch_size`), so this is one resolution at different semantic depths.

Early stopping makes a shallow request proportionally cheaper — stage 0 alone costs 1.21 ms instead of the 4.09 ms a full run needs, while asking for all four stages costs the same as before:

![get_pyramid early stop, latency by requested stages](assets/pyramid.png)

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

## Alignment with the official repo

This file is a consolidation of [`facebookresearch/eupe`](https://github.com/facebookresearch/eupe), not a re-derivation. Module names, argument names and `state_dict` keys match the official implementation, so official checkpoints load as-is.

For ConvNeXt the Python API matches as well: `forward_features` takes a `Tensor` or a `List[Tensor]`, `forward_features_list` and `get_intermediate_layers` follow the official signatures, and unknown constructor kwargs are warned about and ignored rather than raising. The ViT here accepts a single `Tensor` only — the official multi-crop list path is not part of this file. `get_pyramid` / `pyramid_channels` / `pyramid_strides` are additions for dense prediction and do not exist upstream.

Against the official repo on the same GPU, every compared output is **bit-identical** (`max|diff| = 0` in fp32 and under `bf16` autocast). ConvNeXt-T is checked with the official `EUPE-ConvNeXt-T` weights (`get_pyramid` / stage maps). ViT-T/S/B are checked with a shared `state_dict` (`forward_features` / `x_norm_patchtokens`). Parameter counts match exactly: 27.82M / 5.49M / 21.60M / 85.67M.

![Implementation gap against bf16 rounding and output magnitude](assets/numerics.png)

That zero is not a small number rounded down. Running the *same* code in `bf16` instead of `fp32` already moves the output by 0.5–0.7% of its magnitude; swapping the official implementation for this file moves it by nothing at all.

## Performance

Inference speed and peak memory are within measurement noise of the official repo (mean relative latency **−1.0%**, i.e. the single file is slightly faster; no case is significantly slower once the 95% CI is taken into account). Timing is paired: official and single-file alternate each round to cancel GPU clock drift.

*RTX 4090 · PyTorch 2.12.1+cu132 · CUDA events · 15 warmup / 20 paired rounds / 20 iters.*

![EUPE inference latency, official repo vs single file](assets/latency.png)

![Paired relative latency per case, mean ± 95% CI](assets/relative_diff.png)

Speed and agreement both hold as the input grows, not only at the three sizes above — across a 256² to 768² sweep the two curves stay on top of each other and `max|diff|` stays at 0:

![Latency across input resolutions](assets/resolution.png)

<details>
<summary><b>Peak GPU memory and the per-case numbers behind these figures</b></summary>

<br>

![Peak GPU memory, official repo vs single file](assets/memory.png)

| Model | Input | Official (ms) | Single-file (ms) | Rel. ± 95% CI | max\|Δ\| |
|---|---|---:|---:|---:|---:|
| ConvNeXt-T | bs1 512² fp32 | 4.14 | 4.16 | +0.0% ± 1.2% | 0 |
| ConvNeXt-T | bs1 512² bf16 | 3.77 | 3.79 | +0.9% ± 2.3% | 0 |
| ConvNeXt-T | bs8 256² bf16 | 4.34 | 4.35 | +0.0% ± 1.1% | 0 |
| ViT-T/16 | bs1 512² fp32 | 7.55 | 7.23 | −2.9% ± 2.1% | 0 |
| ViT-T/16 | bs1 512² bf16 | 8.92 | 8.75 | −0.8% ± 1.4% | 0 |
| ViT-T/16 | bs8 256² bf16 | 8.79 | 8.71 | −1.7% ± 1.8% | 0 |
| ViT-S/16 | bs1 512² fp32 | 7.46 | 7.47 | −1.0% ± 2.2% | 0 |
| ViT-S/16 | bs1 512² bf16 | 7.80 | 7.83 | +0.3% ± 3.5% | 0 |
| ViT-S/16 | bs8 256² bf16 | 8.22 | 7.98 | −2.8% ± 2.6% | 0 |
| ViT-B/16 | bs1 512² fp32 | 10.51 | 10.58 | +0.2% ± 2.3% | 0 |
| ViT-B/16 | bs1 512² bf16 | 8.26 | 8.27 | −2.3% ± 2.3% | 0 |
| ViT-B/16 | bs8 256² bf16 | 9.03 | 8.86 | −2.3% ± 1.7% | 0 |

</details>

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
