# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the FAIR Noncommercial Research License.
"""Single-file EUPE backbone. Official API, PyTorch as the only dependency.

Paper: https://arxiv.org/abs/2603.22387
Official: https://github.com/facebookresearch/eupe
Weights: https://huggingface.co/collections/facebook/eupe/

Module and argument names match the official implementation, so official
checkpoints load as-is and outputs are bit-identical. See README.md for
the model list, downstream API, and usage notes.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union
from urllib.parse import urlparse

import torch
import torch.nn.functional as F
from torch import Tensor, nn

logger = logging.getLogger("eupe")

__all__ = [
    "EUPEVisionTransformer",
    "ConvNeXt",
    "convnext_sizes",
    "eupe_vitt16",
    "eupe_vits16",
    "eupe_vitb16",
    "eupe_convnext_tiny",
    "eupe_convnext_small",
    "eupe_convnext_base",
    "create_eupe",
    "EUPE_MODELS",
    "load_eupe_weights",
    "make_transform",
    "pad_to_multiple",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
]

# Normalization constants of the standard ImageNet eval transform
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ===========================================================================
# Common utilities
# ===========================================================================
def make_2tuple(x: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
    """Turn a scalar into (x, x); a length-2 tuple is returned unchanged."""
    if isinstance(x, tuple):
        assert len(x) == 2
        return x
    assert isinstance(x, int)
    return (x, x)


def pad_to_multiple(x: Tensor, multiple: int, mode: str = "replicate") -> Tuple[Tensor, Tuple[int, int]]:
    """Pad (B,C,H,W) on the right and bottom up to a multiple of ``multiple``.

    Returns:
        (padded tensor, (original H, original W)). Crop features back with the
        original H/W once the backbone has run.
    """
    h, w = x.shape[-2:]
    ph = (-h) % multiple
    pw = (-w) % multiple
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode=mode)
    return x, (h, w)


def resolve_layers_to_take(n: Union[int, Sequence[int]], total: int) -> Tuple[Sequence[int], int]:
    """Resolve which layer indices ``get_intermediate_layers`` should collect.

    Returns the indices plus the deepest one, so the caller can stop as soon as it
    holds everything that was asked for instead of running the whole backbone. An
    int means the last n layers; a sequence means those indices.
    """
    taken = range(total - n, total) if isinstance(n, int) else n
    return taken, max(taken, default=-1)


def drop_path(x: Tensor, drop_prob: float = 0.0, training: bool = False) -> Tensor:
    """Stochastic depth: drop whole residual branches per sample, scaling the kept
    samples by 1/keep_prob."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # sample along batch only, any ndim
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    """Stochastic depth."""

    def __init__(self, drop_prob: Optional[float] = None) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        return drop_path(x, self.drop_prob, self.training)


# ===========================================================================
# ViT components
# ===========================================================================
class RopePositionEmbedding(nn.Module):
    """Axial 2D rotary position embedding, no learnable parameters.

    Only builds the sin/cos tables; the rotation itself is applied to Q/K inside
    attention. Positions are encoded relatively, which lets the model extrapolate
    to input resolutions never seen during training.

    Args:
        base: base of the frequency geometric series; mutually exclusive with
            min_period + max_period.
        normalize_coords: normalize by the longer side, the shorter side, or each
            axis independently.
        shift_coords / jitter_coords / rescale_coords: train-time coordinate
            augmentation (global shift, per-axis scale, global scale). None disables.
    """

    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int,
        base: Optional[float] = 100.0,
        min_period: Optional[float] = None,
        max_period: Optional[float] = None,
        normalize_coords: Literal["min", "max", "separate"] = "separate",
        shift_coords: Optional[float] = None,
        jitter_coords: Optional[float] = None,
        rescale_coords: Optional[float] = None,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        # Head dim must be divisible by 4: half for sin/cos, then half per H/W axis
        assert embed_dim % (4 * num_heads) == 0
        both_periods = min_period is not None and max_period is not None
        if (base is None and not both_periods) or (base is not None and both_periods):
            raise ValueError("Either `base` or `min_period`+`max_period` must be provided.")

        D_head = embed_dim // num_heads
        self.base = base
        self.min_period = min_period
        self.max_period = max_period
        self.D_head = D_head
        self.normalize_coords = normalize_coords
        self.shift_coords = shift_coords
        self.jitter_coords = jitter_coords
        self.rescale_coords = rescale_coords

        # periods is not learnable but must stay in the state_dict (persistent=True):
        # the official distillation does teacher.load_state_dict(student.state_dict())
        self.dtype = dtype  # tracked explicitly, do not rely on self.periods.dtype
        self.register_buffer("periods", torch.empty(D_head // 4, device=device, dtype=dtype), persistent=True)
        self._cache_key: Optional[Tuple[Any, ...]] = None
        self._cache: Optional[Tuple[Tensor, Tensor]] = None
        self._init_weights()

    def _invalidate_cache(self) -> None:
        """Drop the eval sin/cos cache. Must run whenever ``periods`` changes."""
        self._cache_key = None
        self._cache = None

    def _load_from_state_dict(self, *args, **kwargs) -> None:
        super()._load_from_state_dict(*args, **kwargs)
        self._invalidate_cache()  # periods was just overwritten in place

    def _init_weights(self) -> None:
        self._invalidate_cache()
        device = self.periods.device
        dtype = self.dtype
        if self.base is not None:
            periods = self.base ** (
                2 * torch.arange(self.D_head // 4, device=device, dtype=dtype) / (self.D_head // 2)
            )
        else:
            base = self.max_period / self.min_period
            exponents = torch.linspace(0, 1, self.D_head // 4, device=device, dtype=dtype)
            periods = base**exponents            # range [1, max/min]
            periods = periods / base             # range [min/max, 1]
            periods = periods * self.max_period  # range [min_period, max_period]
        self.periods.data = periods

    def forward(self, *, H: int, W: int) -> Tuple[Tensor, Tensor]:
        """Return (sin, cos), both shaped [H*W, D_head].

        The official implementation rebuilds the tables inside the block loop, once
        per block, because the coordinate augmentation draws fresh values every call.
        That augmentation is train-only, so in eval a single table serves every block
        and every forward at a given resolution; caching it removes 12 rebuilds per
        forward without changing a single output value. Callers must treat the
        returned tensors as read-only.
        """
        if self.training:
            return self._build(H=H, W=W)
        # An inference tensor cannot be saved for backward, so a table built under
        # inference_mode must not leak into a grad-enabled forward.
        key = (H, W, self.periods.device, self.dtype, torch.is_inference_mode_enabled())
        if self._cache_key != key:
            self._cache_key = key
            self._cache = self._build(H=H, W=W)
        return self._cache

    def _build(self, *, H: int, W: int) -> Tuple[Tensor, Tensor]:
        device = self.periods.device
        dd = {"device": device, "dtype": self.dtype}

        # Pixel-center coordinates, normalized to [-1, +1]
        if self.normalize_coords == "max":
            max_HW = max(H, W)
            coords_h = torch.arange(0.5, H, **dd) / max_HW
            coords_w = torch.arange(0.5, W, **dd) / max_HW
        elif self.normalize_coords == "min":
            min_HW = min(H, W)
            coords_h = torch.arange(0.5, H, **dd) / min_HW
            coords_w = torch.arange(0.5, W, **dd) / min_HW
        elif self.normalize_coords == "separate":
            coords_h = torch.arange(0.5, H, **dd) / H
            coords_w = torch.arange(0.5, W, **dd) / W
        else:
            raise ValueError(f"Unknown normalize_coords: {self.normalize_coords}")
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)  # [H, W, 2]
        coords = coords.flatten(0, 1)  # [HW, 2]
        coords = 2.0 * coords - 1.0

        if self.training and self.shift_coords is not None:
            shift_hw = torch.empty(2, **dd).uniform_(-self.shift_coords, self.shift_coords)
            coords += shift_hw[None, :]

        if self.training and self.jitter_coords is not None:
            jitter_max = math.log(self.jitter_coords)
            jitter_hw = torch.empty(2, **dd).uniform_(-jitter_max, jitter_max).exp()
            coords *= jitter_hw[None, :]

        if self.training and self.rescale_coords is not None:
            rescale_max = math.log(self.rescale_coords)
            rescale_hw = torch.empty(1, **dd).uniform_(-rescale_max, rescale_max).exp()
            coords *= rescale_hw

        angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]  # [HW, 2, D/4]
        angles = angles.flatten(1, 2)  # [HW, D/2]
        angles = angles.tile(2)        # [HW, D]
        return (torch.sin(angles), torch.cos(angles))


class PatchEmbed(nn.Module):
    """Patchify and project: (B,C,H,W) -> (B,N,D), or (B,H',W',D) if flatten_embedding=False."""

    def __init__(
        self,
        img_size: Union[int, Tuple[int, int]] = 224,
        patch_size: Union[int, Tuple[int, int]] = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
        flatten_embedding: bool = True,
    ) -> None:
        super().__init__()
        image_HW = make_2tuple(img_size)
        patch_HW = make_2tuple(patch_size)
        patch_grid_size = (image_HW[0] // patch_HW[0], image_HW[1] // patch_HW[1])

        self.img_size = image_HW
        self.patch_size = patch_HW
        self.patches_resolution = patch_grid_size
        self.num_patches = patch_grid_size[0] * patch_grid_size[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.flatten_embedding = flatten_embedding

        # A conv with stride=kernel=patch is equivalent to patchify + linear projection
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_HW, stride=patch_HW)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = self.proj(x)  # B C H' W'
        H, W = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)  # B N C
        x = self.norm(x)
        if not self.flatten_embedding:
            x = x.reshape(-1, H, W, self.embed_dim)  # B H' W' C
        return x

    def reset_parameters(self) -> None:
        k = 1 / (self.in_chans * (self.patch_size[0] ** 2))
        nn.init.uniform_(self.proj.weight, -math.sqrt(k), math.sqrt(k))
        if self.proj.bias is not None:
            nn.init.uniform_(self.proj.bias, -math.sqrt(k), math.sqrt(k))


class LayerScale(nn.Module):
    """Scale a residual branch by a learnable per-channel gain, initialized very
    small to stabilize deep training."""

    def __init__(self, dim: int, init_values: Union[float, Tensor] = 1e-5, inplace: bool = False, device=None) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(torch.empty(dim, device=device))
        self.init_values = init_values

    def reset_parameters(self) -> None:
        nn.init.constant_(self.gamma, self.init_values)

    def forward(self, x: Tensor) -> Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class RMSNorm(nn.Module):
    """Root-mean-square scaling only: no mean subtraction, no bias."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def reset_parameters(self) -> None:
        nn.init.constant_(self.weight, 1)

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        # Normalize in fp32 and cast back to avoid low-precision issues
        return self._norm(x.float()).type_as(x) * self.weight


class Mlp(nn.Module):
    """Two-layer feed-forward network: fc1 -> act -> fc2."""

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
        device=None,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias, device=device)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias, device=device)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward: w3(silu(w1 x) * w2 x), hidden dim aligned to ``align_to``."""

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Optional[Callable[..., nn.Module]] = None,
        drop: float = 0.0,
        bias: bool = True,
        align_to: int = 8,
        device=None,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        # Gating adds a third projection, so scale the hidden dim by 2/3 to keep the
        # parameter count on par with Mlp
        d = int(hidden_features * 2 / 3)
        swiglu_hidden_features = d + (-d % align_to)
        self.w1 = nn.Linear(in_features, swiglu_hidden_features, bias=bias, device=device)
        self.w2 = nn.Linear(in_features, swiglu_hidden_features, bias=bias, device=device)
        self.w3 = nn.Linear(swiglu_hidden_features, out_features, bias=bias, device=device)

    def forward(self, x: Tensor) -> Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class LinearKMaskedBias(nn.Linear):
    """Fused QKV projection that masks the bias of K to zero.

    A bias on K only adds a query-independent constant to the attention logits,
    which softmax cancels out, so it is a redundant parameter. It is masked instead
    of removed to keep the checkpoint layout identical to a plain qkv projection.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        o = self.out_features
        assert o % 3 == 0
        if self.bias is not None:
            self.register_buffer("bias_mask", torch.full_like(self.bias, fill_value=math.nan))

    def reset_parameters(self) -> None:
        super().reset_parameters()
        self._reset_bias_mask()

    def _reset_bias_mask(self) -> None:
        """Fill the mask as [1..1, 0..0, 1..1] over the q / k / v segments."""
        if getattr(self, "bias_mask", None) is None:
            return
        o = self.out_features
        self.bias_mask.fill_(1)
        self.bias_mask[o // 3 : 2 * o // 3].fill_(0)

    def forward(self, input: Tensor) -> Tensor:
        masked_bias = self.bias * self.bias_mask.to(self.bias.dtype) if self.bias is not None else None
        return F.linear(input, self.weight, masked_bias)


def rope_rotate_half(x: Tensor) -> Tensor:
    # x:   [ x0  x1  x2  x3  x4  x5]
    # out: [-x3 -x4 -x5  x0  x1  x2]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    # Real-valued form of the complex rotation
    return (x * cos) + (rope_rotate_half(x) * sin)


class SelfAttention(nn.Module):
    """Multi-head self-attention with optional 2D RoPE, using PyTorch native SDPA."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        linear_class = LinearKMaskedBias if mask_k_bias else nn.Linear
        self.qkv = linear_class(dim, dim * 3, bias=qkv_bias, device=device)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias, device=device)
        self.proj_drop = nn.Dropout(proj_drop)

    def apply_rope(self, q: Tensor, k: Tensor, rope: Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tensor]:
        # Compute in the dtype of rope, then cast back to the original q/k dtypes
        q_dtype, k_dtype = q.dtype, k.dtype
        sin, cos = rope
        q = q.to(dtype=sin.dtype)
        k = k.to(dtype=sin.dtype)
        # The sequence prefix holds CLS and storage tokens, which have no spatial
        # position and are therefore not rotated
        prefix = q.shape[-2] - sin.shape[-2]
        assert prefix >= 0
        q = torch.cat((q[:, :, :prefix, :], rope_apply(q[:, :, prefix:, :], sin, cos)), dim=-2)
        k = torch.cat((k[:, :, :prefix, :], rope_apply(k[:, :, prefix:, :], sin, cos)), dim=-2)
        return q.to(dtype=q_dtype), k.to(dtype=k_dtype)

    def compute_attention(self, qkv: Tensor, attn_bias=None, rope=None) -> Tensor:
        assert attn_bias is None
        B, N, _ = qkv.shape
        C = self.qkv.in_features

        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        x = F.scaled_dot_product_attention(q, k, v)
        return x.transpose(1, 2).reshape([B, N, C])

    def forward(self, x: Tensor, attn_bias=None, rope=None) -> Tensor:
        attn_v = self.compute_attention(self.qkv(x), attn_bias=attn_bias, rope=rope)
        return self.proj_drop(self.proj(attn_v))


class SelfAttentionBlock(nn.Module):
    """Pre-norm Transformer block: (LN -> Attn -> LayerScale) + (LN -> FFN -> LayerScale).

    ``drop_path`` follows the DINOv3 sample-subset residual formulation: the residual
    is computed on a random subset of the batch and added back scaled by
    batch/subset, which matches stochastic depth in expectation.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values: Optional[float] = None,
        drop_path: float = 0.0,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_class: Callable[..., nn.Module] = SelfAttention,
        ffn_layer: Callable[..., nn.Module] = Mlp,
        mask_k_bias: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = attn_class(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            mask_k_bias=mask_k_bias,
            device=device,
        )
        self.ls1 = LayerScale(dim, init_values=init_values, device=device) if init_values else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = ffn_layer(
            in_features=dim,
            hidden_features=int(dim * ffn_ratio),
            act_layer=act_layer,
            drop=drop,
            bias=ffn_bias,
            device=device,
        )
        self.ls2 = LayerScale(dim, init_values=init_values, device=device) if init_values else nn.Identity()

        self.sample_drop_ratio = drop_path

    @staticmethod
    def _maybe_index_rope(rope: Optional[Tuple[Tensor, Tensor]], indices: Tensor) -> Optional[Tuple[Tensor, Tensor]]:
        if rope is None:
            return None
        sin, cos = rope
        assert sin.ndim == cos.ndim
        # Only a batched rope (per-sample under train-time augmentation) needs indexing
        return (sin[indices], cos[indices]) if sin.ndim == 4 else (sin, cos)

    def forward(self, x: Tensor, rope: Optional[Tuple[Tensor, Tensor]] = None) -> Tensor:
        if not (self.training and self.sample_drop_ratio > 0.0):
            x_attn = x + self.ls1(self.attn(self.norm1(x), rope=rope))
            return x_attn + self.ls2(self.mlp(self.norm2(x_attn)))

        b = x.shape[0]
        sample_subset_size = max(int(b * (1 - self.sample_drop_ratio)), 1)
        residual_scale_factor = b / sample_subset_size

        indices_1 = torch.randperm(b, device=x.device)[:sample_subset_size]
        residual_1 = self.attn(self.norm1(x[indices_1]), rope=self._maybe_index_rope(rope, indices_1))
        x_attn = torch.index_add(
            x, dim=0, source=self.ls1(residual_1), index=indices_1, alpha=residual_scale_factor
        )

        indices_2 = torch.randperm(b, device=x.device)[:sample_subset_size]
        residual_2 = self.mlp(self.norm2(x_attn[indices_2]))
        return torch.index_add(
            x_attn, dim=0, source=self.ls2(residual_2), index=indices_2, alpha=residual_scale_factor
        )


_FFN_LAYERS: Dict[str, Callable[..., nn.Module]] = {
    "mlp": Mlp,
    "swiglu": SwiGLUFFN,
    "swiglu32": lambda **kw: SwiGLUFFN(align_to=32, **kw),
    "swiglu64": lambda **kw: SwiGLUFFN(align_to=64, **kw),
    "swiglu128": lambda **kw: SwiGLUFFN(align_to=128, **kw),
}

_NORM_LAYERS: Dict[str, Callable[..., nn.Module]] = {
    "layernorm": lambda dim: nn.LayerNorm(dim, eps=1e-6),
    "layernormbf16": lambda dim: nn.LayerNorm(dim, eps=1e-5),
    "rmsnorm": RMSNorm,
}

_ROPE_DTYPES: Dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def _init_weights_vit(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    if isinstance(module, LinearKMaskedBias):
        module._reset_bias_mask()
    if isinstance(module, (nn.LayerNorm, RMSNorm, LayerScale, PatchEmbed)):
        module.reset_parameters()


class EUPEVisionTransformer(nn.Module):
    """EUPE ViT, a DINOv3-family encoder with RoPE and optional storage tokens.

    There is no learnable absolute position embedding; all positional information
    comes from RoPE. Any input resolution divisible by patch_size works directly,
    with no position embedding interpolation.

    Args:
        n_storage_tokens: number of register tokens, which absorb global information
            and thereby keep the patch features clean.
        mask_k_bias: zero out the bias of K in the qkv projection, see LinearKMaskedBias.
        untie_cls_and_patch_norms: use separate output norms for CLS/storage and
            patch tokens.
    """

    def __init__(
        self,
        *,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        pos_embed_rope_base: float = 100.0,
        pos_embed_rope_min_period: Optional[float] = None,
        pos_embed_rope_max_period: Optional[float] = None,
        pos_embed_rope_normalize_coords: Literal["min", "max", "separate"] = "separate",
        pos_embed_rope_shift_coords: Optional[float] = None,
        pos_embed_rope_jitter_coords: Optional[float] = None,
        pos_embed_rope_rescale_coords: Optional[float] = None,
        pos_embed_rope_dtype: str = "bf16",
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_path_rate: float = 0.0,
        layerscale_init: Optional[float] = None,
        norm_layer: str = "layernorm",
        ffn_layer: str = "mlp",
        ffn_bias: bool = True,
        proj_bias: bool = True,
        n_storage_tokens: int = 0,
        mask_k_bias: bool = False,
        untie_cls_and_patch_norms: bool = False,
        device: Any = None,
        **ignored_kwargs,
    ):
        super().__init__()
        norm_layer_cls = _NORM_LAYERS[norm_layer]

        self.num_features = self.embed_dim = embed_dim
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            flatten_embedding=False,
        )

        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim, device=device))
        self.n_storage_tokens = n_storage_tokens
        if self.n_storage_tokens > 0:
            self.storage_tokens = nn.Parameter(torch.empty(1, n_storage_tokens, embed_dim, device=device))

        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            base=pos_embed_rope_base,
            min_period=pos_embed_rope_min_period,
            max_period=pos_embed_rope_max_period,
            normalize_coords=pos_embed_rope_normalize_coords,
            shift_coords=pos_embed_rope_shift_coords,
            jitter_coords=pos_embed_rope_jitter_coords,
            rescale_coords=pos_embed_rope_rescale_coords,
            dtype=_ROPE_DTYPES[pos_embed_rope_dtype],
            device=device,
        )

        ffn_layer_cls = _FFN_LAYERS[ffn_layer]
        self.blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=ffn_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    drop_path=drop_path_rate,
                    norm_layer=norm_layer_cls,
                    act_layer=nn.GELU,
                    ffn_layer=ffn_layer_cls,
                    init_values=layerscale_init,
                    mask_k_bias=mask_k_bias,
                    device=device,
                )
                for _ in range(depth)
            ]
        )

        # By default one norm covers all tokens; when untied, CLS/storage get their own
        self.norm = norm_layer_cls(embed_dim)
        self.untie_cls_and_patch_norms = untie_cls_and_patch_norms
        self.cls_norm = norm_layer_cls(embed_dim) if untie_cls_and_patch_norms else None

        self.head = nn.Identity()
        self.mask_token = nn.Parameter(torch.empty(1, embed_dim, device=device))

    # -- Initialization ----------------------------------------------------
    def init_weights(self) -> None:
        self.rope_embed._init_weights()
        nn.init.normal_(self.cls_token, std=0.02)
        if self.n_storage_tokens > 0:
            nn.init.normal_(self.storage_tokens, std=0.02)
        nn.init.zeros_(self.mask_token)
        self.apply(_init_weights_vit)

    # -- Forward -----------------------------------------------------------
    def prepare_tokens_with_masks(self, x: Tensor, masks: Optional[Tensor] = None) -> Tuple[Tensor, Tuple[int, int]]:
        x = self.patch_embed(x)
        B, H, W, _ = x.shape
        x = x.flatten(1, 2)  # (B, HW, D)

        if masks is not None:
            x = torch.where(masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x)
            cls_token = self.cls_token
        else:
            # Adding 0*mask_token keeps it in the graph when no mask is given,
            # otherwise DDP errors out on a parameter that received no gradient
            cls_token = self.cls_token + 0 * self.mask_token

        prefix = [cls_token.expand(B, -1, -1)]
        if self.n_storage_tokens > 0:
            prefix.append(self.storage_tokens.expand(B, -1, -1))
        x = torch.cat(prefix + [x], dim=1)
        return x, (H, W)

    def _apply_norms(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Return the normalized (CLS+storage, patch) tokens."""
        n_prefix = self.n_storage_tokens + 1
        if self.untie_cls_and_patch_norms:
            return self.cls_norm(x[:, :n_prefix]), self.norm(x[:, n_prefix:])
        x_norm = self.norm(x)
        return x_norm[:, :n_prefix], x_norm[:, n_prefix:]

    def forward_features(self, x: Tensor, masks: Optional[Tensor] = None) -> Dict[str, Tensor]:
        """Run all blocks and return the token-level output dict (official key names)."""
        x, (H, W) = self.prepare_tokens_with_masks(x, masks)
        for blk in self.blocks:
            x = blk(x, self.rope_embed(H=H, W=W) if self.rope_embed is not None else None)
        x_norm_cls_reg, x_norm_patch = self._apply_norms(x)
        return {
            "x_norm_clstoken": x_norm_cls_reg[:, 0],
            "x_storage_tokens": x_norm_cls_reg[:, 1:],
            "x_norm_patchtokens": x_norm_patch,
            "x_prenorm": x,
            "masks": masks,
            "patch_grid": (H, W),
        }

    def _get_intermediate_layers(self, x: Tensor, n: Union[int, Sequence[int]] = 1) -> List[Tensor]:
        x, (H, W) = self.prepare_tokens_with_masks(x)
        blocks_to_take, deepest = resolve_layers_to_take(n, len(self.blocks))
        output = []
        for i, blk in enumerate(self.blocks):
            if i > deepest:
                break
            x = blk(x, self.rope_embed(H=H, W=W) if self.rope_embed is not None else None)
            if i in blocks_to_take:
                output.append(x)
        assert len(output) == len(blocks_to_take), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output

    def get_intermediate_layers(
        self,
        x: Tensor,
        *,
        n: Union[int, Sequence[int]] = 1,
        reshape: bool = False,
        return_class_token: bool = False,
        return_extra_tokens: bool = False,
        norm: bool = True,
    ):
        """Take intermediate layer outputs, for linear probes or DPT-style heads.

        Runs only as deep as the deepest requested layer, so a shallow request is
        proportionally cheaper: ``n=[0, 1]`` costs two blocks, not the full depth.

        Args:
            n: an int takes the last n layers; a sequence takes those layer indices.
            reshape: if True, restore patch tokens to (B, C, h, w) feature maps.
        """
        outputs = self._get_intermediate_layers(x, n)
        if norm:
            normed = []
            for out in outputs:
                if self.untie_cls_and_patch_norms:
                    n_prefix = self.n_storage_tokens + 1
                    normed.append(
                        torch.cat((self.cls_norm(out[:, :n_prefix]), self.norm(out[:, n_prefix:])), dim=1)
                    )
                else:
                    normed.append(self.norm(out))
            outputs = normed
        class_tokens = [out[:, 0] for out in outputs]
        extra_tokens = [out[:, 1 : self.n_storage_tokens + 1] for out in outputs]
        outputs = [out[:, self.n_storage_tokens + 1 :] for out in outputs]
        if reshape:
            B, _, h, w = x.shape
            outputs = [
                out.reshape(B, h // self.patch_size, w // self.patch_size, -1).permute(0, 3, 1, 2).contiguous()
                for out in outputs
            ]
        if return_class_token and return_extra_tokens:
            return tuple(zip(outputs, class_tokens, extra_tokens))
        if return_class_token:
            return tuple(zip(outputs, class_tokens))
        if return_extra_tokens:
            return tuple(zip(outputs, extra_tokens))
        return tuple(outputs)

    # -- Unified downstream API --------------------------------------------
    default_feature_layers = 4  # take the last 4 blocks by default

    def get_feature_maps(self, x: Tensor, layers: Union[int, Sequence[int], None] = None) -> List[Tensor]:
        """Return a list of dense feature maps, each shaped (B, C, h, w).

        All ViT layers share the same spatial resolution (stride=patch_size), so this
        yields features at one resolution but different semantic depths --
        ``feature_strides`` is constant here, unlike on ConvNeXt.
        """
        layers = self.default_feature_layers if layers is None else layers
        return list(self.get_intermediate_layers(x, n=layers, reshape=True, norm=True))

    def _num_feature_maps(self, layers: Union[int, Sequence[int], None]) -> int:
        layers = self.default_feature_layers if layers is None else layers
        return layers if isinstance(layers, int) else len(layers)

    def feature_channels(self, layers: Union[int, Sequence[int], None] = None) -> List[int]:
        return [self.embed_dim] * self._num_feature_maps(layers)

    def feature_strides(self, layers: Union[int, Sequence[int], None] = None) -> List[int]:
        return [self.patch_size] * self._num_feature_maps(layers)

    def forward(self, *args, is_training: bool = False, **kwargs):
        ret = self.forward_features(*args, **kwargs)
        return ret if is_training else self.head(ret["x_norm_clstoken"])


# Alias matching the official class name, for drop-in import replacement
DinoVisionTransformer = EUPEVisionTransformer


# ===========================================================================
# ConvNeXt
# ===========================================================================
class ConvNeXtLayerNorm(nn.Module):
    """LayerNorm supporting both channels_last (B,H,W,C) and channels_first (B,C,H,W)."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6, data_format: str = "channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class ConvNeXtBlock(nn.Module):
    """ConvNeXt block: 7x7 depthwise conv -> LN -> 1x1 expand -> GELU -> 1x1 project
    -> LayerScale.

    The 1x1 convs are implemented as Linear in (N,H,W,C) layout, which is the official
    choice and slightly faster in PyTorch, hence the two permutes.
    """

    def __init__(self, dim: int, drop_path: float = 0.0, layer_scale_init_value: float = 1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = ConvNeXtLayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
            if layer_scale_init_value > 0
            else None
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (N,C,H,W) -> (N,H,W,C)
        x = self.pwconv2(self.act(self.pwconv1(self.norm(x))))
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # (N,H,W,C) -> (N,C,H,W)
        return shortcut + self.drop_path(x)


class ConvNeXt(nn.Module):
    """EUPE ConvNeXt encoder; its 4 stages correspond to stride 4/8/16/32.

    A single forward pass yields the full feature pyramid, which suits downstream
    tasks that need multiple scales such as detection, segmentation and pose.

    Args:
        in_chans: number of input channels.
        depths: number of blocks per stage.
        dims: number of channels per stage.
        drop_path_rate: maximum stochastic depth rate, increasing linearly with depth.
        layer_scale_init_value: LayerScale init value; <=0 disables it.
        patch_size: pseudo patch size. When set, ``get_intermediate_layers`` resamples
            feature maps to the resolution of a ViT with that patch size so ViT heads
            line up; None means no resampling.
    """

    def __init__(
        self,
        in_chans: int = 3,
        depths: Sequence[int] = (3, 3, 9, 3),
        dims: Sequence[int] = (96, 192, 384, 768),
        drop_path_rate: float = 0.0,
        layer_scale_init_value: float = 1e-6,
        patch_size: Optional[int] = None,
        **ignored_kwargs,
    ):
        super().__init__()
        if len(ignored_kwargs) > 0:
            logger.warning(f"Ignored kwargs: {ignored_kwargs}")
        del ignored_kwargs

        depths, dims = list(depths), list(dims)

        # stem plus 3 intermediate downsampling layers
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(
            nn.Sequential(
                nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
                ConvNeXtLayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
            )
        )
        for i in range(3):
            self.downsample_layers.append(
                nn.Sequential(
                    ConvNeXtLayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                    nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
                )
            )

        # Reproduce np.linspace step by step: compute step first, multiply by i, take
        # stop for the last entry. Writing rate*i/(n-1) rounds differently and lands
        # 1 ULP away from the original implementation.
        total_blocks = sum(depths)
        div = total_blocks - 1
        if div > 0:
            step = drop_path_rate / div
            dp_rates = [i * step for i in range(total_blocks)]
            dp_rates[-1] = drop_path_rate
        else:
            dp_rates = [0.0] * total_blocks

        self.stages = nn.ModuleList()
        cur = 0
        for i in range(4):
            self.stages.append(
                nn.Sequential(
                    *[
                        ConvNeXtBlock(
                            dim=dims[i],
                            drop_path=dp_rates[cur + j],
                            layer_scale_init_value=layer_scale_init_value,
                        )
                        for j in range(depths[i])
                    ]
                )
            )
            cur += depths[i]

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.head = nn.Identity()  # no classification head

        self.embed_dim = dims[-1]
        self.embed_dims = dims
        self.n_blocks = len(self.downsample_layers)
        self.chunked_blocks = False
        self.n_storage_tokens = 0
        # norms[i] belongs to stage i and only the last one actually normalizes. It is
        # the very same module as self.norm, so the state_dict carries both norm.* and
        # norms.3.* keys, matching the official implementation.
        self.norms = nn.ModuleList([nn.Identity() for _ in range(3)])
        self.norms.append(self.norm)

        self.patch_size = patch_size
        self.input_pad_size = 4  # the stem is a kernel=stride=4 conv

    # -- Initialization ----------------------------------------------------
    def init_weights(self) -> None:
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.LayerNorm, ConvNeXtLayerNorm)):
            module.reset_parameters()
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    # -- Forward -----------------------------------------------------------
    def _feature_tokens(self, x: Tensor, masks: Optional[Tensor]) -> Dict[str, Tensor]:
        """Build the official token dict from a (N, C, H, W) feature map."""
        x_pool = x.mean([-2, -1])  # global average pooling, (N, C, H, W) -> (N, C)
        patches = torch.flatten(x, 2).transpose(1, 2)
        x_norm = self.norm(torch.cat([x_pool.unsqueeze(1), patches], dim=1))
        return {
            "x_norm_clstoken": x_norm[:, 0],
            "x_storage_tokens": x_norm[:, 1 : self.n_storage_tokens + 1],
            "x_norm_patchtokens": x_norm[:, self.n_storage_tokens + 1 :],
            "x_prenorm": patches,
            "masks": masks,
        }

    def forward_features(
        self, x: Union[Tensor, List[Tensor]], masks: Optional[Tensor] = None
    ) -> Union[Dict[str, Tensor], List[Dict[str, Tensor]]]:
        """Return token dict(s) matching the ViT API, with CLS from global average pooling.

        A single ``Tensor`` runs the four stages inline and returns one dict, which
        additionally carries ``patch_grid``. A ``List[Tensor]`` delegates to
        ``forward_features_list``; in that case ``masks`` must be a list of the same
        length (entries may be ``None``), matching the official EUPE API.
        """
        if isinstance(x, Tensor):
            for i in range(4):
                x = self.downsample_layers[i](x)
                x = self.stages[i](x)
            out = self._feature_tokens(x, masks)
            out["patch_grid"] = tuple(x.shape[-2:])  # local extension
            return out
        return self.forward_features_list(x, masks)

    def forward_features_list(
        self, x_list: List[Tensor], masks_list: List[Optional[Tensor]]
    ) -> List[Dict[str, Tensor]]:
        """Run the encoder on a list of images, matching the official EUPE API."""
        output = []
        for x, masks in zip(x_list, masks_list):
            for i in range(4):
                x = self.downsample_layers[i](x)
                x = self.stages[i](x)
            output.append(self._feature_tokens(x, masks))
        return output

    def _get_intermediate_layers(self, x: Tensor, n: Union[int, Sequence[int]] = 1) -> List[List[Tensor]]:
        h, w = x.shape[-2:]
        total = len(self.downsample_layers)
        blocks_to_take, deepest = resolve_layers_to_take(n, total)
        output = []
        for i in range(min(total, deepest + 1)):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            if i in blocks_to_take:
                x_patches = x
                if self.patch_size is not None:
                    # Resample to the feature-map resolution of a ViT with this patch size
                    x_patches = F.interpolate(
                        x, size=(h // self.patch_size, w // self.patch_size), mode="bilinear", antialias=True
                    )
                output.append([x.mean([-2, -1]), x_patches])
        assert len(output) == len(blocks_to_take), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output

    def get_intermediate_layers(
        self,
        x: Tensor,
        n: Union[int, Sequence[int]] = 1,
        reshape: bool = False,
        return_class_token: bool = False,
        norm: bool = True,
    ):
        """Take intermediate stage outputs, mirroring the ViT API; only stage 3 has a
        real norm.

        Like ``get_feature_maps``, this runs only as deep as the deepest requested stage.
        """
        outputs = self._get_intermediate_layers(x, n)

        if norm:
            nchw_shapes = [out[-1].shape for out in outputs]
            norms = self.norms[-n:] if isinstance(n, int) else [self.norms[i] for i in n]
            outputs = [
                (nrm(cls_token), nrm(patches.flatten(-2, -1).permute(0, 2, 1)))
                for (cls_token, patches), nrm in zip(outputs, norms)
            ]
            if reshape:
                outputs = [
                    (cls_token, patches.permute(0, 2, 1).reshape(*nchw).contiguous())
                    for (cls_token, patches), nchw in zip(outputs, nchw_shapes)
                ]
        elif not reshape:
            outputs = [(cls_token, patches.flatten(-2, -1).permute(0, 2, 1)) for (cls_token, patches) in outputs]

        class_tokens = [out[0] for out in outputs]
        outputs = [out[1] for out in outputs]
        if return_class_token:
            return tuple(zip(outputs, class_tokens))
        return tuple(outputs)

    # -- Unified downstream API --------------------------------------------
    default_feature_layers = (0, 1, 2, 3)

    def get_feature_maps(self, x: Tensor, layers: Union[int, Sequence[int], None] = None) -> List[Tensor]:
        """Return maps of the selected stages (B, C_s, h_s, w_s), native resolution,
        not normalized.

        Runs only as deep as required: requesting ``[0, 1]`` stops after stage 1 and
        never touches stages 2 and 3. Results come back in ascending stage order.

        Args:
            layers: a sequence of stage indices, or an int for the last n stages;
                None uses the class default.
        """
        stages = self._resolve_stages(layers)
        if not stages:
            return []

        wanted = set(stages)
        outputs: Dict[int, Tensor] = {}
        for i in range(max(stages) + 1):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            if i in wanted:
                outputs[i] = x
        return [outputs[s] for s in stages]

    def forward_stages(self, x: Tensor) -> List[Tensor]:
        """All 4 stage maps, native resolution. Convenience wrapper over get_feature_maps."""
        return self.get_feature_maps(x, layers=(0, 1, 2, 3))

    def _resolve_stages(self, layers: Union[int, Sequence[int], None]) -> List[int]:
        if layers is None:
            layers = self.default_feature_layers
        if isinstance(layers, int):  # an int means the last n stages
            if not 1 <= layers <= 4:
                raise ValueError(f"layers as an int must be in [1, 4], got {layers}")
            layers = range(4 - layers, 4)
        stages = sorted(int(s) for s in layers)
        assert all(0 <= s <= 3 for s in stages), "stage index must be in 0..3"
        return stages

    def feature_channels(self, layers: Union[int, Sequence[int], None] = None) -> List[int]:
        return [self.embed_dims[s] for s in self._resolve_stages(layers)]

    def feature_strides(self, layers: Union[int, Sequence[int], None] = None) -> List[int]:
        return [4 * 2**s for s in self._resolve_stages(layers)]

    def forward(self, *args, is_training: bool = False, **kwargs):
        ret = self.forward_features(*args, **kwargs)
        return ret if is_training else self.head(ret["x_norm_clstoken"])


convnext_sizes: Dict[str, Dict[str, List[int]]] = {
    "tiny": dict(depths=[3, 3, 9, 3], dims=[96, 192, 384, 768]),
    "small": dict(depths=[3, 3, 27, 3], dims=[96, 192, 384, 768]),
    "base": dict(depths=[3, 3, 27, 3], dims=[128, 256, 512, 1024]),
    "large": dict(depths=[3, 3, 27, 3], dims=[192, 384, 768, 1536]),
}


# ===========================================================================
# Weight loading
# ===========================================================================
# Distillation heads and the like that official checkpoints may carry but the
# backbone does not need
_IGNORED_CKPT_PREFIXES = ("projectors.", "dino_head.", "ibot_head.", "gram_head.")
_STRIPPED_CKPT_PREFIXES = ("module.", "backbone.", "teacher.backbone.", "student.backbone.")


def _unwrap_state_dict(obj: Any) -> Dict[str, Tensor]:
    """Strip checkpoint wrappers (state_dict / model / teacher, ...) down to a flat dict."""
    if not isinstance(obj, dict):
        raise TypeError(f"cannot parse a state_dict from {type(obj)}")
    for key in ("state_dict", "model", "model_state_dict", "teacher", "student"):
        inner = obj.get(key)
        if isinstance(inner, dict) and any(isinstance(v, Tensor) for v in inner.values()):
            return _unwrap_state_dict(inner)
    return obj


def load_eupe_weights(
    model: nn.Module,
    weights: Union[str, os.PathLike, Dict[str, Tensor]],
    strict: bool = False,
    verbose: bool = True,
) -> Tuple[List[str], List[str]]:
    """Load a local path, a URL or an in-memory state_dict into the backbone.

    Common outer wrappers and ``module.``/``backbone.`` prefixes are handled
    automatically, and keys the backbone does not need (distillation heads) are
    ignored.

    Returns:
        The (missing, unexpected) key lists.
    """
    if isinstance(weights, (str, os.PathLike)):
        path = str(weights)
        if urlparse(path).scheme in ("http", "https"):
            sd = torch.hub.load_state_dict_from_url(path, map_location="cpu")
        else:
            sd = torch.load(path, map_location="cpu", weights_only=True)
    else:
        sd = weights
    sd = _unwrap_state_dict(sd)

    cleaned: Dict[str, Tensor] = {}
    dropped: List[str] = []
    for k, v in sd.items():
        for pref in _STRIPPED_CKPT_PREFIXES:
            if k.startswith(pref):
                k = k[len(pref) :]
                break
        if k.startswith(_IGNORED_CKPT_PREFIXES):
            dropped.append(k)
            continue
        cleaned[k] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=strict)

    # bias_mask is a buffer rather than a parameter and some checkpoints omit it. Its
    # initial value is NaN, so a missing key has to be rebuilt or attention outputs
    # come out all NaN.
    for module in model.modules():
        if isinstance(module, LinearKMaskedBias) and getattr(module, "bias_mask", None) is not None:
            if torch.isnan(module.bias_mask).any():
                module._reset_bias_mask()

    if verbose:
        print(
            f"[EUPE] loaded weights: matched={len(cleaned) - len(unexpected)}, "
            f"missing={len(missing)}, unexpected={len(unexpected)}, ignored={len(dropped)}"
        )
        if missing:
            print(f"[EUPE]   missing keys: {missing}")
        if unexpected:
            print(f"[EUPE]   unexpected keys: {unexpected}")
    return list(missing), list(unexpected)


# ===========================================================================
# Factory functions, configured identically to the official hubconf
# ===========================================================================
# Distillation config shared by all three ViT variants
_VIT_COMMON = dict(
    img_size=224,
    patch_size=16,
    in_chans=3,
    pos_embed_rope_base=100,
    pos_embed_rope_normalize_coords="separate",
    pos_embed_rope_rescale_coords=2,
    pos_embed_rope_dtype="fp32",
    ffn_ratio=4,
    qkv_bias=True,
    drop_path_rate=0.0,
    layerscale_init=1.0e-05,
    norm_layer="layernormbf16",
    ffn_layer="mlp",
    ffn_bias=True,
    proj_bias=True,
    n_storage_tokens=4,
    mask_k_bias=True,
)


def _make_vit(
    embed_dim: int,
    depth: int,
    num_heads: int,
    weights: Union[str, os.PathLike, Dict[str, Tensor], None] = None,
    verbose: bool = True,
    **kwargs,
) -> EUPEVisionTransformer:
    cfg = dict(_VIT_COMMON, embed_dim=embed_dim, depth=depth, num_heads=num_heads)
    cfg.update(kwargs)
    model = EUPEVisionTransformer(**cfg)
    model.init_weights()  # init first so missing checkpoint keys leave nothing uninitialized
    if weights is not None:
        load_eupe_weights(model, weights, verbose=verbose)
    return model


def eupe_vitt16(weights=None, verbose: bool = True, **kwargs) -> EUPEVisionTransformer:
    """EUPE ViT-T/16 (~6M)."""
    return _make_vit(192, 12, 3, weights=weights, verbose=verbose, **kwargs)


def eupe_vits16(weights=None, verbose: bool = True, **kwargs) -> EUPEVisionTransformer:
    """EUPE ViT-S/16 (~21M)."""
    return _make_vit(384, 12, 6, weights=weights, verbose=verbose, **kwargs)


def eupe_vitb16(weights=None, verbose: bool = True, **kwargs) -> EUPEVisionTransformer:
    """EUPE ViT-B/16 (~86M)."""
    return _make_vit(768, 12, 12, weights=weights, verbose=verbose, **kwargs)


def _make_convnext(
    size: str,
    weights: Union[str, os.PathLike, Dict[str, Tensor], None] = None,
    verbose: bool = True,
    **kwargs,
) -> ConvNeXt:
    cfg = dict(
        in_chans=3,
        depths=convnext_sizes[size]["depths"],
        dims=convnext_sizes[size]["dims"],
        drop_path_rate=0.0,
        layer_scale_init_value=1e-6,
    )
    cfg.update(kwargs)
    model = ConvNeXt(**cfg)
    if weights is not None:
        load_eupe_weights(model, weights, verbose=verbose)
    else:
        model.init_weights()
    return model


def eupe_convnext_tiny(weights=None, verbose: bool = True, **kwargs) -> ConvNeXt:
    """EUPE ConvNeXt-T (~29M)."""
    return _make_convnext("tiny", weights=weights, verbose=verbose, **kwargs)


def eupe_convnext_small(weights=None, verbose: bool = True, **kwargs) -> ConvNeXt:
    """EUPE ConvNeXt-S (~50M)."""
    return _make_convnext("small", weights=weights, verbose=verbose, **kwargs)


def eupe_convnext_base(weights=None, verbose: bool = True, **kwargs) -> ConvNeXt:
    """EUPE ConvNeXt-B (~89M)."""
    return _make_convnext("base", weights=weights, verbose=verbose, **kwargs)


EUPE_MODELS: Dict[str, Callable[..., nn.Module]] = {
    "eupe_vitt16": eupe_vitt16,
    "eupe_vits16": eupe_vits16,
    "eupe_vitb16": eupe_vitb16,
    "eupe_convnext_tiny": eupe_convnext_tiny,
    "eupe_convnext_small": eupe_convnext_small,
    "eupe_convnext_base": eupe_convnext_base,
}


def create_eupe(name: str, weights=None, **kwargs) -> nn.Module:
    """Build a backbone by name, e.g. ``create_eupe("eupe_convnext_tiny", weights="ckpt.pt")``."""
    if name not in EUPE_MODELS:
        raise KeyError(f"unknown EUPE architecture {name!r}, choose from: {sorted(EUPE_MODELS)}")
    return EUPE_MODELS[name](weights=weights, **kwargs)


# ===========================================================================
# Preprocessing
# ===========================================================================
def normalize_images(x: Tensor) -> Tensor:
    """ImageNet-normalize a (B,C,H,W) tensor with values in [0,1], without torchvision."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
    return (x - mean) / std


def make_transform(resize_size: int = 256):
    """The official image preprocessing; requires torchvision. For plain tensors use
    ``normalize_images``."""
    from torchvision.transforms import v2  # imported lazily to keep torchvision optional

    return v2.Compose(
        [
            v2.ToImage(),
            v2.Resize((resize_size, resize_size), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
