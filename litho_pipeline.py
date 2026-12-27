#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone LithoBench inference pipeline.

Input: a layout image.
Output: an optimized mask, the simulated resist image, and auxiliary aerial
image.

This file intentionally does not import any Python module from LithoBench.
The network definitions, checkpoint loading, optical simulation, and the
SimpleILT optimization loop are reproduced locally.  Only the pretrained
weights and optical kernels are read from the LithoBench checkout.

The model definitions and the optical simulator are derived from LithoBench
(MIT License, Copyright (c) 2023 Su Zheng).
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

__all__ = [
    "DATASETS",
    "ILT_MODELS",
    "LITHO_MODELS",
    "InferenceResult",
    "LithoPipeline",
    "infer",
]

REALTYPE = torch.float32
COMPLEXTYPE = torch.complex64
MASK_THRESHOLD = 0.5
PIXEL_MIN = 0.0
PIXEL_MAX = 1.0

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_LITHOBENCH_ROOT = SCRIPT_DIR / "lithobench"

ILT_MODELS: Tuple[str, ...] = (
    "GANOPC",
    "NeuralILT",
    "DAMOILT",
    "CFNOILT",
    "pyilt",
)
LITHO_MODELS: Tuple[str, ...] = (
    "LithoGAN",
    "DOINN",
    "DAMOLitho",
    "CFNOLitho",
    "pylitho",
)
DATASETS: Tuple[str, ...] = ("MetalSet", "ViaSet", "StdMetal", "StdContact")

# StdMetal and StdContact have no separately trained checkpoints.  The official
# evaluation commands reuse the MetalSet and ViaSet checkpoints respectively.
_WEIGHT_DATASET = {
    "MetalSet": "MetalSet",
    "ViaSet": "ViaSet",
    "StdMetal": "MetalSet",
    "StdContact": "ViaSet",
}

_ILT_ALIASES = {name.lower(): name for name in ILT_MODELS}
_ILT_ALIASES.update({"simpleilt": "pyilt"})

_LITHO_ALIASES = {name.lower(): name for name in LITHO_MODELS}
_LITHO_ALIASES.update({"simplelitho": "pylitho", "simple-litho": "pylitho"})

_DATASET_ALIASES = {name.lower(): name for name in DATASETS}

# Values used by the simple optical model (config/lithosimple.txt) and the
# simple reference ILT (config/simpleilt.txt).
SIM_KERNEL_NUM = 24
SIM_TARGET_DENSITY = 0.225
SIM_PRINT_STEEPNESS = 50.0
SIM_DOSE_NOM = 1.00
SIM_DOSE_MAX = 1.02
SIM_DOSE_MIN = 0.98

PYILT_STEEPNESS = 4.0
PYILT_TARGET_DENSITY = 0.225
PYILT_WEIGHT_PVBL2 = 1.0
PYILT_WEIGHT_PVBAND = 0.0
PYILT_STEP_SIZE = 0.32


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _canonical_name(value: str, aliases: Mapping[str, str], kind: str, choices: Sequence[str]) -> str:
    key = str(value).strip().lower()
    if key in aliases:
        return aliases[key]
    raise ValueError(
        f"Unsupported {kind}: {value!r}. Choose from: {', '.join(choices)}"
    )


def _canonical_dataset(value: str) -> str:
    return _canonical_name(value, _DATASET_ALIASES, "dataset", DATASETS)


def _resolve_device(device: Union[str, torch.device, None]) -> torch.device:
    if device is None or str(device).lower() == "auto":
        resolved = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved = torch.device(device)
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        if resolved.index is not None and resolved.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Invalid CUDA device index: {resolved} "
                f"(visible devices: {torch.cuda.device_count()})"
            )
    if resolved.type not in ("cpu", "cuda"):
        raise ValueError(f"Only cpu / cuda / auto are supported, got: {device!r}")
    return resolved


def _torch_load(path: Path, *, weights_only: bool = True) -> Any:
    """Load a pickle while remaining compatible with older PyTorch releases."""

    try:
        return torch.load(str(path), map_location="cpu", weights_only=weights_only)
    except TypeError:  # torch < 1.13 has no weights_only argument
        return torch.load(str(path), map_location="cpu")


def _read_state_dict(path: Path) -> Dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Pretrained checkpoint not found: {path}\n"
            "Check that --weights-root / --lithobench-root point to the "
            "LithoBench checkout containing saved/."
        )

    obj = _torch_load(path, weights_only=True)
    # Support a raw state_dict as well as a few common checkpoint wrappers.
    for key in ("state_dict", "model_state_dict", "model", "netG", "net"):
        candidate = obj.get(key) if isinstance(obj, dict) else None
        if isinstance(candidate, dict) and candidate and all(
            torch.is_tensor(value) for value in candidate.values()
        ):
            obj = candidate
            break

    if not isinstance(obj, dict) or not obj:
        raise RuntimeError(f"Unrecognized checkpoint format: {path}")
    if not all(torch.is_tensor(value) for value in obj.values()):
        raise RuntimeError(f"Checkpoint contains non-tensor entries: {path}")

    cleaned: Dict[str, torch.Tensor] = {}
    for key, value in obj.items():
        while key.startswith("module."):
            key = key[len("module.") :]
        cleaned[key] = value
    return cleaned


def _resize_nearest(tensor: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """Resize a NCHW tensor with nearest-neighbour interpolation."""
    if tuple(tensor.shape[-2:]) == tuple(size):
        return tensor
    return F.interpolate(tensor, size=size, mode="nearest")


def _resize_soft(tensor: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """Resize a continuous NCHW tensor for display/return."""
    if tuple(tensor.shape[-2:]) == tuple(size):
        return tensor
    return F.interpolate(tensor, size=size, mode="bilinear", align_corners=False)


def _resize_binary(tensor: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """Resize a binary HxW or 1x1xHxW tensor without introducing new values."""
    if tensor.ndim == 2:
        if tuple(tensor.shape) == tuple(size):
            return tensor
        out = F.interpolate(
            tensor.to(torch.float32)[None, None], size=size, mode="nearest"
        )[0, 0]
        return out >= MASK_THRESHOLD
    if tensor.ndim == 4:
        if tuple(tensor.shape[-2:]) == tuple(size):
            return tensor
        out = F.interpolate(tensor.to(torch.float32), size=size, mode="nearest")
        return out >= MASK_THRESHOLD
    raise ValueError(f"Expected a 2D or 4D tensor, got shape: {tuple(tensor.shape)}")


def _normalize_numeric(array: np.ndarray) -> np.ndarray:
    """Normalize numeric image samples to float32 [0, 1].

    Accepted conventions: bool / integer 0..1, 8-bit (uint8, int, float)
    0..255, 16-bit uint16, or float values already in [0, 1].
    """
    arr = np.asarray(array)
    if arr.dtype == np.bool_:
        return arr.astype(np.float32)
    if np.issubdtype(arr.dtype, np.integer):
        max_value = float(arr.max()) if arr.size else 0.0
        # A common representation of a binary layout is an integer array with
        # values {0, 1}, including uint8/uint16 arrays.  Detect that before
        # applying the 8-bit / 16-bit full-range scaling.
        if max_value <= 1.0:
            return np.clip(arr.astype(np.float32), 0.0, 1.0)
        if arr.dtype == np.uint8:
            return arr.astype(np.float32) / 255.0
        if arr.dtype == np.uint16:
            return arr.astype(np.float32) / 65535.0
        # Signed integer images are usually 8-bit; if not, use the observed
        # range so 0..255 int64 masks and 16-bit-in-int32 images both behave
        # sensibly.
        scale = 255.0 if max_value <= 255.0 else max_value
        return np.clip(arr.astype(np.float32) / scale, 0.0, 1.0)
    arr_float = arr.astype(np.float32)
    if arr_float.size and float(arr_float.max()) > 1.5:
        arr_float = arr_float / 255.0
    return np.clip(arr_float, PIXEL_MIN, PIXEL_MAX).astype(np.float32)


def _to_float_image(array: np.ndarray) -> np.ndarray:
    """Convert a numeric 2D/HWC image to float32 in [0, 1]."""
    arr = np.asarray(array)
    if arr.ndim == 3:
        if arr.shape[-1] in (1, 3, 4):
            if arr.shape[-1] == 1:
                arr = arr[..., 0]
            else:
                rgb = _normalize_numeric(arr[..., :3])
                arr = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
        elif arr.shape[0] in (1, 3, 4):
            # Accept channel-first arrays as a convenience.
            return _to_float_image(np.moveaxis(arr, 0, -1))
        else:
            raise ValueError(f"Unrecognized image channel layout: {arr.shape}")
    if arr.ndim != 2:
        raise ValueError(
            f"Input image must be a 2D grayscale or HxWxC image, got shape: {arr.shape}"
        )
    return _normalize_numeric(arr)


def _pil_grayscale_numeric(image: Image.Image) -> np.ndarray:
    """Return numeric grayscale samples without clipping high-bit-depth images.

    Pillow's ``convert("L")`` clips 16-bit grayscale samples above 255 instead of
    rescaling them.  Keep raw samples for 16-bit / integer / float modes and let
    :func:`_normalize_numeric` scale them, while using Pillow's conversion for
    ordinary 8-bit RGB/palette images.
    """
    image = ImageOps.exif_transpose(image)
    mode = image.mode
    if mode in ("I", "F") or mode.startswith("I;16"):
        return np.asarray(image).copy()
    return np.asarray(image.convert("L"), dtype=np.uint8).copy()


def _load_image(source: Union[str, Path, Image.Image, np.ndarray]) -> np.ndarray:
    """Load the input layout as a float32 grayscale image in [0, 1]."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Input image not found: {path}")
        with Image.open(path) as image:
            array = _pil_grayscale_numeric(image)
        return _to_float_image(array)
    if isinstance(source, Image.Image):
        return _to_float_image(_pil_grayscale_numeric(source))
    if isinstance(source, np.ndarray):
        return _to_float_image(source)
    raise TypeError(
        "Input must be an image path, PIL.Image, or numpy.ndarray; "
        f"got: {type(source).__name__}"
    )


def _float_to_uint8_image(array: np.ndarray, invert: bool = False):
    if invert:
        array = 1 - array
    return Image.fromarray(np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint8))


def _float_to_binary_image(array: np.ndarray, invert: bool = False):
    a = 0 if invert else 255
    b = 255 if invert else 0
    return Image.fromarray(np.where(array > 0.5, a, b).astype(np.uint8))


def _save_float_image(path: Path, array: np.ndarray, invert: bool = False) -> None:
    _float_to_uint8_image(array, invert).save(path)


def _save_binary_image(path: Path, array: np.ndarray, invert: bool = False) -> None:
    _float_to_binary_image(array, invert).save(path)


# ---------------------------------------------------------------------------
# Network building blocks (reproduced from LithoBench)
# ---------------------------------------------------------------------------


def _conv2d_layer(
    ch_in: int,
    ch_out: int,
    kernel_size: int,
    stride: int,
    padding: Union[int, str],
    bias: bool = True,
    norm: bool = True,
    relu: bool = False,
) -> nn.Sequential:
    layers: List[nn.Module] = [
        nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )
    ]
    if norm:
        layers.append(nn.BatchNorm2d(ch_out, affine=bias))
    if relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _repeat2d_layer(
    n: int,
    ch_in: int,
    ch_out: int,
    kernel_size: int,
    stride: int,
    padding: Union[int, str],
    bias: bool = True,
    norm: bool = True,
    relu: bool = False,
) -> nn.Sequential:
    layers: List[nn.Module] = []
    for idx in range(n):
        layers.append(
            nn.Conv2d(
                ch_in if idx == 0 else ch_out,
                ch_out,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=bias,
            )
        )
        if norm:
            layers.append(nn.BatchNorm2d(ch_out, affine=bias))
        if relu:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _deconv2d_layer(
    ch_in: int,
    ch_out: int,
    kernel_size: int,
    stride: int,
    padding: int,
    output_padding: int,
    bias: bool = True,
    norm: bool = True,
    relu: bool = False,
) -> nn.Sequential:
    layers: List[nn.Module] = [
        nn.ConvTranspose2d(
            ch_in,
            ch_out,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )
    ]
    if norm:
        layers.append(nn.BatchNorm2d(ch_out, affine=bias))
    if relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _sepconv2d_layer(
    ch_in: int,
    ch_out: int,
    kernel_size: int,
    stride: int,
    padding: Union[int, str],
    bias: bool = True,
    norm: bool = True,
    relu: bool = False,
) -> nn.Sequential:
    layers: List[nn.Module] = [
        nn.Conv2d(
            ch_in,
            ch_out,
            groups=ch_in,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )
    ]
    if norm:
        layers.append(nn.BatchNorm2d(ch_out, affine=bias))
    if relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def _spsr_layer(
    r: int,
    ch_in: int,
    ch_out: int,
    kernel_size: int,
    stride: int,
    padding: int,
    bias: bool = True,
    norm: bool = True,
    relu: bool = False,
) -> nn.Sequential:
    layers: List[nn.Module] = [
        nn.Conv2d(
            ch_in,
            ch_out * (r ** 2),
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        ),
        nn.PixelShuffle(r),
    ]
    if norm:
        layers.append(nn.BatchNorm2d(ch_out, affine=bias))
    if relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# ILT networks (target -> mask)
# ---------------------------------------------------------------------------


class _UNetNeuralILT(nn.Module):
    """U-Net used by NeuralILT.  Output is a mask probability in [0, 1]."""

    def __init__(self) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.upscale = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.sigmoid = nn.Sigmoid()
        self.conv1 = _repeat2d_layer(2, 1, 64, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv2 = _repeat2d_layer(2, 64, 128, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv3 = _repeat2d_layer(2, 128, 256, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv4 = _repeat2d_layer(2, 256, 512, kernel_size=3, stride=1, padding=1, relu=True)
        self.deconv4 = _repeat2d_layer(
            2, 256 + 512, 256, kernel_size=3, stride=1, padding=1, relu=True
        )
        self.deconv3 = _repeat2d_layer(
            2, 128 + 256, 128, kernel_size=3, stride=1, padding=1, relu=True
        )
        self.deconv2 = _repeat2d_layer(
            2, 64 + 128, 64, kernel_size=3, stride=1, padding=1, relu=True
        )
        self.deconv1 = _conv2d_layer(
            64, 1, kernel_size=3, stride=1, padding=1, norm=False, relu=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv1 = self.conv1(x)
        x = self.pool(conv1)
        conv2 = self.conv2(x)
        x = self.pool(conv2)
        conv3 = self.conv3(x)
        x = self.pool(conv3)
        x = self.conv4(x)
        x = self.upscale(x)
        x = torch.cat([x, conv3], dim=1)
        x = self.deconv4(x)
        x = self.upscale(x)
        x = torch.cat([x, conv2], dim=1)
        x = self.deconv3(x)
        x = self.upscale(x)
        x = torch.cat([x, conv1], dim=1)
        x = self.deconv2(x)
        x = self.deconv1(x)
        return self.sigmoid(x)


class _GANOPCGenerator(nn.Module):
    """Generator used by GANOPC.  Logits are followed by a sigmoid here."""

    def __init__(self) -> None:
        super().__init__()
        conv1 = _conv2d_layer(1, 16, kernel_size=5, stride=2, padding=2, relu=True)
        conv2 = _conv2d_layer(16, 64, kernel_size=5, stride=2, padding=2, relu=True)
        conv3 = _conv2d_layer(64, 128, kernel_size=5, stride=2, padding=2, relu=True)
        conv4 = _conv2d_layer(128, 512, kernel_size=5, stride=2, padding=2, relu=True)
        conv5 = _conv2d_layer(512, 1024, kernel_size=5, stride=2, padding=2, relu=True)
        spsr5 = _spsr_layer(2, 1024, 512, kernel_size=3, stride=1, padding=1, relu=True)
        spsr4 = _spsr_layer(2, 512, 128, kernel_size=3, stride=1, padding=1, relu=True)
        spsr3 = _spsr_layer(2, 128, 64, kernel_size=3, stride=1, padding=1, relu=True)
        spsr2 = _spsr_layer(2, 64, 16, kernel_size=3, stride=1, padding=1, relu=True)
        spsr1 = _spsr_layer(
            2, 16, 1, kernel_size=3, stride=1, padding=1, norm=False, relu=False
        )
        self._seq = nn.Sequential(
            conv1, conv2, conv3, conv4, conv5, spsr5, spsr4, spsr3, spsr2, spsr1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self._seq(x))


class _ConvBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Union[int, str] = 1,
        leaky: bool = False,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=True,
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True) if not leaky else nn.LeakyReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _DeconvBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        output_padding: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                output_padding=output_padding,
                bias=True,
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _DAMOGeneratorBase(nn.Module):
    """Shared body of the DAMOILT/DAMOLitho generators."""

    def __init__(self) -> None:
        super().__init__()
        n1 = 32
        filters = [n1 * 2, n1 * 4, n1 * 8, n1 * 16, n1 * 32]

        self.conv_head = _ConvBlock(1, n1, kernel_size=7, stride=1, padding=3)
        self.conv0 = _ConvBlock(n1, filters[0], stride=2)
        self.conv1 = _ConvBlock(filters[0], filters[1], stride=2)
        self.conv2 = _ConvBlock(filters[1], filters[2], stride=2)
        self.conv3 = _ConvBlock(filters[2], filters[3], stride=2)
        self.conv4 = _ConvBlock(filters[3], filters[4], stride=2)

        for idx in range(9):
            setattr(self, f"res{idx}", _ConvBlock(filters[4], filters[4], stride=1))

        self.deconv0 = _DeconvBlock(filters[0], n1, stride=2)
        self.deconv1 = _DeconvBlock(filters[1], filters[0], stride=2)
        self.deconv2 = _DeconvBlock(filters[2], filters[1], stride=2)
        self.deconv3 = _DeconvBlock(filters[3], filters[2], stride=2)
        self.deconv4 = _DeconvBlock(filters[4], filters[3], stride=2)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_head(x)
        x = self.conv0(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        for idx in range(9):
            x = getattr(self, f"res{idx}")(x)
        return x

    def _decode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.deconv4(x)
        x = self.deconv3(x)
        x = self.deconv2(x)
        x = self.deconv1(x)
        return self.deconv0(x)


class _DAMOILTGenerator(_DAMOGeneratorBase):
    def __init__(self) -> None:
        super().__init__()
        self.conv_tail = nn.Conv2d(32, 1, kernel_size=7, stride=1, padding=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.conv_tail(self._decode(self._encode(x))))


class _DAMOLithoGenerator(_DAMOGeneratorBase):
    def __init__(self) -> None:
        super().__init__()
        self.conv_tail_l = nn.Conv2d(32, 1, kernel_size=7, stride=1, padding=3)
        self.conv_tail_r = nn.Conv2d(32, 1, kernel_size=7, stride=1, padding=3)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self._decode(self._encode(x))
        return torch.sigmoid(self.conv_tail_l(x)), torch.sigmoid(self.conv_tail_r(x))


class _ComplexLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.fc_r = nn.Linear(in_features, out_features)
        self.fc_i = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.complex(
            self.fc_r(x.real) - self.fc_i(x.imag),
            self.fc_r(x.imag) + self.fc_i(x.real),
        )


def _split_patches(x: torch.Tensor, size: int) -> torch.Tensor:
    """Equivalent of einops rearrange:
    'b c (h s1) (w s2) -> b (h w) (s1 s2 c)' with s1=s2=size.
    """
    b, c, height, width = x.shape
    h, w = height // size, width // size
    patches = x.reshape(b, c, h, size, w, size)
    patches = patches.permute(0, 2, 4, 3, 5, 1).contiguous()
    return patches.reshape(b, h * w, size * size * c)


class _CFNO(nn.Module):
    def __init__(
        self,
        c: int = 1,
        d: int = 16,
        k: int = 16,
        s: int = 1,
        *,
        legacy_complex_fc: bool,
    ) -> None:
        super().__init__()
        self.c = c
        self.d = d
        self.k = k
        self.s = s
        self.size = (128, 128)
        in_features = self.c * (self.k ** 2)
        if legacy_complex_fc:
            # CFNOILT checkpoint: cfnoX.fc.fc_r.* / fc_i.*
            self.fc: nn.Module = _ComplexLinear(in_features, self.d)
        else:
            # CFNOLitho checkpoint: complex nn.Linear at cfnoX.fc.*
            self.fc = nn.Linear(in_features, self.d, dtype=COMPLEXTYPE)
        self.conv = _sepconv2d_layer(
            self.d, self.d, kernel_size=2 * self.s + 1, stride=1, padding="same", relu=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batchsize, _, height, width = x.shape
        h = height // self.k
        w = width // self.k
        patches = _split_patches(x, self.k).reshape(-1, self.c * (self.k ** 2))
        fft = torch.fft.fft(patches, dim=-1)
        fc = self.fc(fft)
        ifft = torch.fft.ifft(fc, dim=-1).real
        ifft = ifft.reshape(batchsize, h, w, self.d).permute(0, 3, 1, 2).contiguous()
        conved = self.conv(ifft)
        return F.interpolate(conved, size=self.size)


class _CFNOILTNet(nn.Module):
    """CFNONet used by CFNOILT.  Output is a mask probability."""

    def __init__(self) -> None:
        super().__init__()
        self.cfno0 = _CFNO(c=1, d=16, k=16, s=1, legacy_complex_fc=True)
        self.cfno1 = _CFNO(c=1, d=32, k=32, s=1, legacy_complex_fc=True)
        self.cfno2 = _CFNO(c=1, d=64, k=64, s=1, legacy_complex_fc=True)

        self.conv0a = _conv2d_layer(1, 32, kernel_size=3, stride=2, padding=1, relu=True)
        self.conv0b = _repeat2d_layer(2, 32, 32, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv1a = _conv2d_layer(32, 64, kernel_size=3, stride=2, padding=1, relu=True)
        self.conv1b = _repeat2d_layer(2, 64, 64, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv2a = _conv2d_layer(64, 128, kernel_size=3, stride=2, padding=1, relu=True)
        self.conv2b = _repeat2d_layer(2, 128, 128, kernel_size=3, stride=1, padding=1, relu=True)
        self.branch = nn.Sequential(
            self.conv0a, self.conv0b, self.conv1a, self.conv1b, self.conv2a, self.conv2b
        )

        self.deconv0a = _deconv2d_layer(
            16 + 32 + 64 + 128, 128, kernel_size=3, stride=2, padding=1, output_padding=1, relu=True
        )
        self.deconv0b = _repeat2d_layer(2, 128, 128, kernel_size=3, stride=1, padding=1, relu=True)
        self.deconv1a = _deconv2d_layer(
            128, 64, kernel_size=3, stride=2, padding=1, output_padding=1, relu=True
        )
        self.deconv1b = _repeat2d_layer(2, 64, 64, kernel_size=3, stride=1, padding=1, relu=True)
        self.deconv2a = _deconv2d_layer(
            64, 32, kernel_size=3, stride=2, padding=1, output_padding=1, relu=True
        )
        self.deconv2b = _repeat2d_layer(2, 32, 32, kernel_size=3, stride=1, padding=1, relu=True)

        self.conv3 = _conv2d_layer(32, 32, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv4 = _conv2d_layer(32, 32, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv5 = _conv2d_layer(32, 32, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv6 = _conv2d_layer(32, 1, kernel_size=3, stride=1, padding=1, norm=False, relu=False)
        self.sigmoid = nn.Sigmoid()

        self.tail = nn.Sequential(
            self.deconv0a,
            self.deconv0b,
            self.deconv1a,
            self.deconv1b,
            self.deconv2a,
            self.deconv2b,
            self.conv3,
            self.conv4,
            self.conv5,
            self.conv6,
            self.sigmoid,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = torch.cat(
            [self.cfno0(x), self.cfno1(x), self.cfno2(x), self.branch(x)], dim=1
        )
        return self.tail(feat)


class _CFNOLithoNet(nn.Module):
    """CFNONet used by CFNOLitho.  Output is (aerial, resist)."""

    def __init__(self) -> None:
        super().__init__()
        self.cfno0 = _CFNO(c=1, d=16, k=16, s=1, legacy_complex_fc=False)
        self.cfno1 = _CFNO(c=1, d=32, k=32, s=1, legacy_complex_fc=False)
        self.cfno2 = _CFNO(c=1, d=64, k=64, s=1, legacy_complex_fc=False)

        self.conv0a = _conv2d_layer(1, 32, kernel_size=3, stride=2, padding=1, relu=True)
        self.conv0b = _repeat2d_layer(2, 32, 32, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv1a = _conv2d_layer(32, 64, kernel_size=3, stride=2, padding=1, relu=True)
        self.conv1b = _repeat2d_layer(2, 64, 64, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv2a = _conv2d_layer(64, 128, kernel_size=3, stride=2, padding=1, relu=True)
        self.conv2b = _repeat2d_layer(2, 128, 128, kernel_size=3, stride=1, padding=1, relu=True)
        self.branch = nn.Sequential(
            self.conv0a, self.conv0b, self.conv1a, self.conv1b, self.conv2a, self.conv2b
        )

        self.deconv0a = _deconv2d_layer(
            16 + 32 + 64 + 128, 128, kernel_size=3, stride=2, padding=1, output_padding=1, relu=True
        )
        self.deconv0b = _repeat2d_layer(2, 128, 128, kernel_size=3, stride=1, padding=1, relu=True)
        self.deconv1a = _deconv2d_layer(
            128, 64, kernel_size=3, stride=2, padding=1, output_padding=1, relu=True
        )
        self.deconv1b = _repeat2d_layer(2, 64, 64, kernel_size=3, stride=1, padding=1, relu=True)
        self.deconv2a = _deconv2d_layer(
            64, 32, kernel_size=3, stride=2, padding=1, output_padding=1, relu=True
        )
        self.deconv2b = _repeat2d_layer(2, 32, 32, kernel_size=3, stride=1, padding=1, relu=True)

        self.conv3 = _conv2d_layer(32, 32, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv4 = _conv2d_layer(32, 32, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv5 = _conv2d_layer(32, 32, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv6l = _conv2d_layer(32, 1, kernel_size=3, stride=1, padding=1, norm=False, relu=False)
        self.conv6r = _conv2d_layer(32, 1, kernel_size=3, stride=1, padding=1, norm=False, relu=False)
        self.sigmoid = nn.Sigmoid()

        self.tail = nn.Sequential(
            self.deconv0a,
            self.deconv0b,
            self.deconv1a,
            self.deconv1b,
            self.deconv2a,
            self.deconv2b,
            self.conv3,
            self.conv4,
            self.conv5,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = torch.cat(
            [self.cfno0(x), self.cfno1(x), self.cfno2(x), self.branch(x)], dim=1
        )
        x = self.tail(feat)
        return torch.sigmoid(self.conv6l(x)), torch.sigmoid(self.conv6r(x))


# ---------------------------------------------------------------------------
# Lithography simulation networks (mask -> aerial, resist)
# ---------------------------------------------------------------------------


class _LithoGANGenerator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.upscale = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.sigmoid = nn.Sigmoid()
        self.conv1 = _conv2d_layer(1, 64, kernel_size=5, stride=1, padding="same", relu=True)
        self.conv2 = _conv2d_layer(64, 128, kernel_size=5, stride=1, padding="same", relu=True)
        self.conv3 = _conv2d_layer(128, 256, kernel_size=5, stride=1, padding="same", relu=True)
        self.conv4 = _conv2d_layer(256, 512, kernel_size=5, stride=1, padding="same", relu=True)
        self.conv5 = _conv2d_layer(512, 512, kernel_size=5, stride=1, padding="same", relu=True)
        self.conv6 = _conv2d_layer(512, 512, kernel_size=5, stride=1, padding="same", relu=True)
        self.conv7 = _conv2d_layer(512, 512, kernel_size=5, stride=1, padding="same", relu=True)
        self.conv8 = _conv2d_layer(512, 512, kernel_size=5, stride=1, padding="same", relu=True)
        self.deconv8 = _conv2d_layer(512, 512, kernel_size=5, stride=1, padding="same", relu=True)
        self.deconv7 = _conv2d_layer(512, 512, kernel_size=5, stride=1, padding="same", relu=True)
        self.deconv6 = _conv2d_layer(512, 512, kernel_size=5, stride=1, padding="same", relu=True)
        self.deconv5 = _conv2d_layer(512, 512, kernel_size=5, stride=1, padding="same", relu=True)
        self.deconv4 = _conv2d_layer(512, 256, kernel_size=5, stride=1, padding="same", relu=True)
        self.deconv3 = _conv2d_layer(256, 128, kernel_size=5, stride=1, padding="same", relu=True)
        self.deconv2 = _conv2d_layer(128, 64, kernel_size=5, stride=1, padding="same", relu=True)
        self.deconv1l = _conv2d_layer(64, 1, kernel_size=5, stride=1, padding="same", norm=False, relu=False)
        self.deconv1r = _conv2d_layer(64, 1, kernel_size=5, stride=1, padding="same", norm=False, relu=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.conv1(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.pool(x)
        x = self.conv3(x)
        x = self.pool(x)
        x = self.conv4(x)
        x = self.pool(x)
        x = self.conv5(x)
        x = self.pool(x)
        x = self.conv6(x)
        x = self.pool(x)
        x = self.conv7(x)
        x = self.pool(x)
        x = self.conv8(x)
        x = self.pool(x)
        x = self.upscale(x)
        x = self.deconv8(x)
        x = self.upscale(x)
        x = self.deconv7(x)
        x = self.upscale(x)
        x = self.deconv6(x)
        x = self.upscale(x)
        x = self.deconv5(x)
        x = self.upscale(x)
        x = self.deconv4(x)
        x = self.upscale(x)
        x = self.deconv3(x)
        x = self.upscale(x)
        x = self.deconv2(x)
        x = self.upscale(x)
        return self.sigmoid(self.deconv1l(x)), self.sigmoid(self.deconv1r(x))


class _RFNO(nn.Module):
    def __init__(self, out_channels: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.scale = 1 / out_channels
        self.weights0 = nn.Parameter(
            self.scale * torch.rand(1, out_channels, 1, 1, dtype=COMPLEXTYPE)
        )
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(1, out_channels, modes1, modes2, dtype=COMPLEXTYPE)
        )
        self.weights2 = nn.Parameter(
            self.scale * torch.rand(1, out_channels, modes1, modes2, dtype=COMPLEXTYPE)
        )

    @staticmethod
    def _compl_mul2d(
        input_tensor: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", input_tensor, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batchsize = x.shape[0]
        x_ft = torch.fft.rfft2(x)
        x_ft = x_ft * self.weights0
        out_ft = torch.zeros(
            batchsize,
            self.out_channels,
            x.size(-2),
            x.size(-1) // 2 + 1,
            dtype=COMPLEXTYPE,
            device=x.device,
        )
        out_ft[:, :, : self.modes1, : self.modes2] = self._compl_mul2d(
            x_ft[:, :, : self.modes1, : self.modes2], self.weights1
        )
        out_ft[:, :, -self.modes1 :, : self.modes2] = self._compl_mul2d(
            x_ft[:, :, -self.modes1 :, : self.modes2], self.weights2
        )
        return torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))


class _DOINNNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rfno = _RFNO(64, modes1=32, modes2=32)
        self.conv0 = _conv2d_layer(1, 16, kernel_size=3, stride=2, padding=1, relu=True)
        self.conv1 = _conv2d_layer(16, 32, kernel_size=3, stride=2, padding=1, relu=True)
        self.conv2 = _conv2d_layer(32, 64, kernel_size=3, stride=2, padding=1, relu=True)

        self.deconv0 = _deconv2d_layer(
            128, 32, kernel_size=3, stride=2, padding=1, output_padding=1, relu=True
        )
        self.deconv1 = _deconv2d_layer(
            64, 16, kernel_size=3, stride=2, padding=1, output_padding=1, relu=True
        )
        self.deconv2 = _deconv2d_layer(
            32, 16, kernel_size=3, stride=2, padding=1, output_padding=1, relu=True
        )

        self.conv3 = _conv2d_layer(16, 16, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv4 = _conv2d_layer(16, 16, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv5 = _conv2d_layer(16, 8, kernel_size=3, stride=1, padding=1, relu=True)
        self.conv6l = _conv2d_layer(8, 1, kernel_size=3, stride=1, padding=1, norm=False, relu=False)
        self.conv6r = _conv2d_layer(8, 1, kernel_size=3, stride=1, padding=1, norm=False, relu=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        br0 = self.rfno(F.avg_pool2d(x, kernel_size=8, stride=8))
        br1_0 = self.conv0(x)
        br1_1 = self.conv1(br1_0)
        br1_2 = self.conv2(br1_1)

        joined = self.deconv0(torch.cat([br0, br1_2], dim=1))
        joined = self.deconv1(torch.cat([joined, br1_1], dim=1))
        joined = self.deconv2(torch.cat([joined, br1_0], dim=1))

        joined = self.conv3(joined)
        joined = self.conv4(joined)
        joined = self.conv5(joined)
        xl = self.sigmoid(self.conv6l(joined))
        xr = self.sigmoid(self.conv6r(joined))
        return xl, xr


# ---------------------------------------------------------------------------
# Pretrained model registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PretrainedSpec:
    cls: Callable[[], nn.Module]
    image_size: int
    weight_file: str


_ILT_SPECS: Dict[str, _PretrainedSpec] = {
    "GANOPC": _PretrainedSpec(_GANOPCGenerator, 256, "netG.pth"),
    "NeuralILT": _PretrainedSpec(_UNetNeuralILT, 512, "net.pth"),
    "DAMOILT": _PretrainedSpec(_DAMOILTGenerator, 1024, "netG.pth"),
    "CFNOILT": _PretrainedSpec(_CFNOILTNet, 1024, "net.pth"),
}

_LITHO_SPECS: Dict[str, _PretrainedSpec] = {
    "LithoGAN": _PretrainedSpec(_LithoGANGenerator, 256, "netG.pth"),
    "DOINN": _PretrainedSpec(_DOINNNet, 1024, "net.pth"),
    "DAMOLitho": _PretrainedSpec(_DAMOLithoGenerator, 1024, "netG.pth"),
    "CFNOLitho": _PretrainedSpec(_CFNOLithoNet, 1024, "net.pth"),
}


# ---------------------------------------------------------------------------
# Optical simulator (pylitho.simple reimplementation)
# ---------------------------------------------------------------------------


class _KernelLithoSimulator(nn.Module):
    """Kernel/FFT optical model used by ``pylitho`` and inside ``pyilt``.

    Forward results match the reference pylitho simple/exact simulator.  We use
    ordinary PyTorch autograd instead of the custom backward function, which
    keeps the code short and gives exact gradients for the pyilt optimization.
    """

    def __init__(
        self,
        kernel_dir: Path,
        *,
        kernel_num: int = SIM_KERNEL_NUM,
        target_density: float = SIM_TARGET_DENSITY,
        print_steepness: float = SIM_PRINT_STEEPNESS,
        dose_nom: float = SIM_DOSE_NOM,
        dose_max: float = SIM_DOSE_MAX,
        dose_min: float = SIM_DOSE_MIN,
    ) -> None:
        super().__init__()
        self.kernel_dir = Path(kernel_dir)
        self.kernel_num = int(kernel_num)
        self.target_density = float(target_density)
        self.print_steepness = float(print_steepness)
        self.dose_nom = float(dose_nom)
        self.dose_max = float(dose_max)
        self.dose_min = float(dose_min)

        kernels = self.kernel_dir / "kernels"
        scales = self.kernel_dir / "scales"
        focus_kernel_path = kernels / "focus.pt"
        defocus_kernel_path = kernels / "defocus.pt"
        focus_scale_path = scales / "focus.pt"
        defocus_scale_path = scales / "defocus.pt"
        for path in (
            focus_kernel_path,
            defocus_kernel_path,
            focus_scale_path,
            defocus_scale_path,
        ):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Optical kernel file required by pylitho is missing: {path}\n"
                    "Check that --lithobench-root points to the LithoBench checkout."
                )

        focus_kernel = _torch_load(focus_kernel_path, weights_only=True)
        defocus_kernel = _torch_load(defocus_kernel_path, weights_only=True)
        focus_scale = _torch_load(focus_scale_path, weights_only=True)
        defocus_scale = _torch_load(defocus_scale_path, weights_only=True)
        focus_kernel = self._validate_kernel(focus_kernel, focus_kernel_path)
        defocus_kernel = self._validate_kernel(defocus_kernel, defocus_kernel_path)
        focus_scale = self._validate_scale(focus_scale, focus_scale_path)
        defocus_scale = self._validate_scale(defocus_scale, defocus_scale_path)

        if focus_kernel.shape[0] < self.kernel_num or defocus_kernel.shape[0] < self.kernel_num:
            raise RuntimeError(
                f"Not enough optical kernels: need {self.kernel_num}, "
                f"focus={focus_kernel.shape[0]}, defocus={defocus_kernel.shape[0]}"
            )
        if focus_scale.numel() < self.kernel_num or defocus_scale.numel() < self.kernel_num:
            raise RuntimeError(
                f"Not enough kernel scales: need {self.kernel_num}, "
                f"focus={focus_scale.numel()}, defocus={defocus_scale.numel()}"
            )
        self.register_buffer("focus_kernel", focus_kernel, persistent=False)
        self.register_buffer("defocus_kernel", defocus_kernel, persistent=False)
        self.register_buffer("focus_scale", focus_scale, persistent=False)
        self.register_buffer("defocus_scale", defocus_scale, persistent=False)

    @staticmethod
    def _validate_kernel(kernel: Any, path: Path) -> torch.Tensor:
        if not torch.is_tensor(kernel) or kernel.ndim != 3:
            raise RuntimeError(f"Invalid optical kernel file: {path}")
        return kernel.permute(2, 0, 1).to(dtype=COMPLEXTYPE).contiguous()

    @staticmethod
    def _validate_scale(scale: Any, path: Path) -> torch.Tensor:
        if not torch.is_tensor(scale) or scale.ndim != 1:
            raise RuntimeError(f"Invalid kernel scale file: {path}")
        return scale.to(dtype=REALTYPE).contiguous()

    @staticmethod
    def _prepare_mask(mask: torch.Tensor) -> Tuple[torch.Tensor, int]:
        if mask.ndim == 2:
            return mask.unsqueeze(0), 2
        if mask.ndim == 3:
            return mask, 3
        if mask.ndim == 4 and mask.shape[1] == 1:
            return mask[:, 0], 4
        raise ValueError(
            "The optical simulator accepts HxW, BxHxW, or Bx1xHxW masks; "
            f"got: {tuple(mask.shape)}"
        )

    @staticmethod
    def _restore_shape(tensor: torch.Tensor, ndim: int) -> torch.Tensor:
        if ndim == 2:
            return tensor[0]
        if ndim == 4:
            return tensor.unsqueeze(1)
        return tensor

    def _aerial(
        self,
        batch: torch.Tensor,
        kernel: torch.Tensor,
        scale: torch.Tensor,
        dose: float,
    ) -> torch.Tensor:
        if batch.device != kernel.device:
            raise ValueError(
                f"Mask device ({batch.device}) and kernel device ({kernel.device}) differ."
            )
        if batch.dtype != REALTYPE:
            batch = batch.to(REALTYPE)

        batch_size, height, width = batch.shape
        # The reference implementation requires at least one kernel footprint.
        # Pad the field (zero mask outside) if a custom image is smaller than the
        # kernel, then crop back after simulation.
        kernel_h, kernel_w = kernel.shape[-2:]
        pad_h = max(0, kernel_h - height)
        pad_w = max(0, kernel_w - width)
        original_size = (height, width)
        if pad_h or pad_w:
            batch = F.pad(batch, (0, pad_w, 0, pad_h))
            height, width = batch.shape[-2:]

        cmask = (batch * dose).to(dtype=COMPLEXTYPE)
        mask_fft = torch.fft.fft2(cmask, norm="forward")
        num_kernels = int(self.kernel_num)
        hh, wh = kernel_h // 2, kernel_w // 2
        output = torch.zeros(
            batch_size,
            num_kernels,
            height,
            width,
            dtype=COMPLEXTYPE,
            device=batch.device,
        )
        output[:, :, : hh + 1, : wh + 1] = (
            mask_fft[:, None, : hh + 1, : wh + 1]
            * kernel[None, :num_kernels, -(hh + 1) :, -(wh + 1) :]
        )
        output[:, :, : hh + 1, -wh:] = (
            mask_fft[:, None, : hh + 1, -wh:]
            * kernel[None, :num_kernels, -(hh + 1) :, :wh]
        )
        output[:, :, -hh:, : wh + 1] = (
            mask_fft[:, None, -hh:, : wh + 1]
            * kernel[None, :num_kernels, :hh, -(wh + 1) :]
        )
        output[:, :, -hh:, -wh:] = (
            mask_fft[:, None, -hh:, -wh:]
            * kernel[None, :num_kernels, :hh, :wh]
        )
        tmp = torch.fft.ifft2(output, norm="forward")
        aerial = (
            scale[:num_kernels][None, :, None, None] * torch.abs(tmp).pow(2)
        ).sum(dim=1)
        if pad_h or pad_w:
            aerial = aerial[:, : original_size[0], : original_size[1]]
        return aerial

    def _aerial_focus(self, batch: torch.Tensor, dose: float) -> torch.Tensor:
        return self._aerial(batch, self.focus_kernel, self.focus_scale, dose)

    def _aerial_defocus(self, batch: torch.Tensor, dose: float) -> torch.Tensor:
        return self._aerial(batch, self.defocus_kernel, self.defocus_scale, dose)

    def _printed(self, aerial: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.print_steepness * (aerial - self.target_density))

    def nominal(self, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return nominal (aerial, printed) for a 2D/3D/4D mask."""
        batch, ndim = self._prepare_mask(mask)
        aerial = self._printed_aerial_nominal(batch)
        printed = self._printed(aerial)
        return self._restore_shape(aerial, ndim), self._restore_shape(printed, ndim)

    def _printed_aerial_nominal(self, batch: torch.Tensor) -> torch.Tensor:
        return self._aerial_focus(batch, self.dose_nom)

    def simulate(
        self, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return nominal/max/min aerial and printed images (same order as pylitho)."""
        batch, ndim = self._prepare_mask(mask)
        aerial_nom = self._aerial_focus(batch, self.dose_nom)
        aerial_max = self._aerial_focus(batch, self.dose_max)
        aerial_min = self._aerial_defocus(batch, self.dose_min)
        printed_nom = self._printed(aerial_nom)
        printed_max = self._printed(aerial_max)
        printed_min = self._printed(aerial_min)
        return (
            self._restore_shape(aerial_nom, ndim),
            self._restore_shape(aerial_max, ndim),
            self._restore_shape(aerial_min, ndim),
            self._restore_shape(printed_nom, ndim),
            self._restore_shape(printed_max, ndim),
            self._restore_shape(printed_min, ndim),
        )

    def forward(
        self, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (printedNom, printedMax, printedMin), matching pylitho."""
        _, _, _, printed_nom, printed_max, printed_min = self.simulate(mask)
        return printed_nom, printed_max, printed_min


# ---------------------------------------------------------------------------
# pyilt (SimpleILT reimplementation)
# ---------------------------------------------------------------------------


class _SimpleILTSolver:
    """Reference-style pixel ILT optimizer.

    The reference simpleilt.py fixes a central ROI and 2048x2048 tiles.  For
    arbitrary user images we optimize the whole tile at the selected square
    resolution; all other defaults follow config/simpleilt.txt.
    """

    def __init__(
        self,
        simulator: _KernelLithoSimulator,
        *,
        iterations: int = 50,
        steepness: float = PYILT_STEEPNESS,
        target_density: float = PYILT_TARGET_DENSITY,
        weight_pvbl2: float = PYILT_WEIGHT_PVBL2,
        weight_pvband: float = PYILT_WEIGHT_PVBAND,
        step_size: float = PYILT_STEP_SIZE,
        verbose: bool = False,
    ) -> None:
        if int(iterations) < 1:
            raise ValueError("pyilt iterations must be >= 1.")
        self.simulator = simulator
        self.iterations = int(iterations)
        self.steepness = float(steepness)
        self.target_density = float(target_density)
        self.weight_pvbl2 = float(weight_pvbl2)
        self.weight_pvband = float(weight_pvband)
        self.step_size = float(step_size)
        self.verbose = bool(verbose)
        self.last_info: Dict[str, Any] = {}

    def solve(self, target: torch.Tensor) -> torch.Tensor:
        if target.ndim != 2:
            raise ValueError(f"pyilt target must be HxW, got: {tuple(target.shape)}")
        if target.device != self.simulator.focus_kernel.device:
            raise ValueError("pyilt target and optical kernels must be on the same device.")
        target = target.to(dtype=REALTYPE)

        with torch.enable_grad():
            params = (target * 2.0 - 1.0).clone().detach().requires_grad_(True)
            optimizer = torch.optim.Adam([params], lr=self.step_size)
            best_loss = float("inf")
            best_l2 = float("inf")
            best_mask: Optional[torch.Tensor] = None
            start = time.perf_counter()

            for idx in range(self.iterations):
                mask = torch.sigmoid(self.steepness * params)
                printed_nom, printed_max, printed_min = self.simulator(mask)
                l2loss = F.mse_loss(printed_nom, target, reduction="sum")
                pvbl2 = F.mse_loss(printed_max, target, reduction="sum") + F.mse_loss(
                    printed_min, target, reduction="sum"
                )
                pvbloss = F.mse_loss(printed_max, printed_min, reduction="sum")
                loss = (
                    l2loss
                    + self.weight_pvbl2 * pvbl2
                    + self.weight_pvband * pvbloss
                )

                loss_value = float(loss.detach().item())
                if best_mask is None or loss_value < best_loss:
                    best_loss = loss_value
                    best_l2 = float(l2loss.detach().item())
                    best_mask = mask.detach().clone()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                if self.verbose and (idx == 0 or (idx + 1) % 10 == 0 or idx + 1 == self.iterations):
                    print(
                        f"  [pyilt] iteration {idx + 1:>4d}/{self.iterations}  "
                        f"loss={loss_value:.4f}  l2={best_l2:.4f}",
                        flush=True,
                    )

            if best_mask is None:
                raise RuntimeError("pyilt did not produce a result.")
            elapsed = time.perf_counter() - start
            self.last_info = {
                "iterations": self.iterations,
                "best_loss": best_loss,
                "best_l2": best_l2,
                "optimization_seconds": elapsed,
            }
            return best_mask.detach()


# ---------------------------------------------------------------------------
# Result object and pipeline
# ---------------------------------------------------------------------------


@dataclass
class InferenceResult:
    """Images and metadata produced by :class:`LithoPipeline`.

    All arrays are CPU numpy arrays with shape HxW:
    mask, aerial, resist, target are float32 in [0, 1] unless documented
    otherwise; mask_binary and printed are uint8 values in {0, 1}.
    """

    mask: np.ndarray
    mask_binary: np.ndarray
    aerial: np.ndarray
    resist: np.ndarray
    printed: np.ndarray
    target: np.ndarray
    info: Dict[str, Any]

    def save(
        self,
        output_dir: Union[str, Path],
        *,
        prefix: str = "result",
        save_soft: bool = False,
    ) -> Dict[str, Path]:
        """Write mask/aerial/resist PNGs and optionally the soft versions."""
        if not prefix:
            prefix = "result"
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        files: Dict[str, Path] = {
            "mask": output_path / f"{prefix}_mask.png",
            "aerial": output_path / f"{prefix}_aerial.png",
            "resist": output_path / f"{prefix}_resist.png",
        }
        _save_binary_image(files["mask"], self.mask_binary)
        _save_float_image(files["aerial"], self.aerial)
        _save_binary_image(files["resist"], self.printed)

        if save_soft:
            files["mask_soft"] = output_path / f"{prefix}_mask_soft.png"
            files["resist_soft"] = output_path / f"{prefix}_resist_soft.png"
            _save_float_image(files["mask_soft"], self.mask)
            _save_float_image(files["resist_soft"], self.resist)
        return files


class LithoPipeline:
    """End-to-end target layout -> mask -> lithography simulation pipeline.

    Parameters
    ----------
    ilt:
        One of GANOPC, NeuralILT, DAMOILT, CFNOILT (pretrained) or pyilt.
    litho:
        One of LithoGAN, DOINN, DAMOLitho, CFNOLitho (pretrained) or pylitho.
    dataset:
        MetalSet/ViaSet selects the matching pretrained checkpoints.
        StdMetal/StdContact are accepted as aliases for MetalSet/ViaSet.
    device:
        ``"auto"``, ``"cpu"``, ``"cuda"`` or a specific CUDA device.
    weights_root:
        Directory containing ``MetalSet_*/`` and ``ViaSet_*/`` checkpoint
        folders.  Defaults to ``<lithobench_root>/saved``.
    lithobench_root:
        LithoBench checkout root.  Defaults to ``lithobench`` next to
        this file and is resolved relative to this file, not the current cwd.
    pyilt_size:
        Square working resolution for the pyilt optimizer.
    pyilt_iterations:
        Number of Adam steps for pyilt.
    binarize_target:
        Threshold the input image at 0.5 before feeding it to the mask model.
        LithoBench layouts are binary, so this is enabled by default.
    """

    def __init__(
        self,
        ilt: str = "NeuralILT",
        litho: str = "DOINN",
        dataset: str = "MetalSet",
        *,
        device: Union[str, torch.device, None] = "auto",
        weights_root: Optional[Union[str, Path]] = None,
        lithobench_root: Optional[Union[str, Path]] = None,
        pyilt_size: int = 1024,
        pyilt_iterations: int = 50,
        binarize_target: bool = True,
        verbose: bool = False,
    ) -> None:
        self.ilt = _canonical_name(ilt, _ILT_ALIASES, "ILT model", ILT_MODELS)
        self.litho = _canonical_name(litho, _LITHO_ALIASES, "lithography model", LITHO_MODELS)
        self.dataset = _canonical_dataset(dataset)
        self.weight_dataset = _WEIGHT_DATASET[self.dataset]
        self.device = _resolve_device(device)
        self.binarize_target = bool(binarize_target)
        self.verbose = bool(verbose)

        self.lithobench_root = Path(
            lithobench_root if lithobench_root is not None else DEFAULT_LITHOBENCH_ROOT
        ).expanduser().resolve()
        self.weights_root = Path(
            weights_root if weights_root is not None else self.lithobench_root / "saved"
        ).expanduser().resolve()

        if int(pyilt_size) < 64:
            raise ValueError("pyilt_size must be >= 64.")
        if int(pyilt_iterations) < 1:
            raise ValueError("pyilt_iterations must be >= 1.")
        self.pyilt_size = int(pyilt_size)
        self.pyilt_iterations = int(pyilt_iterations)

        self._ilt_model: Optional[nn.Module] = None
        self._litho_model: Optional[nn.Module] = None
        self._simulator: Optional[_KernelLithoSimulator] = None
        self._pyilt_solver: Optional[_SimpleILTSolver] = None
        self._ilt_work_size: Optional[Tuple[int, int]] = None
        self._litho_work_size: Optional[Tuple[int, int]] = None
        self._pyilt_last_info: Dict[str, Any] = {}
        self._checkpoints: Dict[str, str] = {}

        needs_simulator = self.ilt == "pyilt" or self.litho == "pylitho"
        if needs_simulator:
            if self.verbose:
                print("[litho_pipeline] loading pylitho optical kernels...", flush=True)
            self._simulator = _KernelLithoSimulator(self.lithobench_root / "kernel").to(
                self.device
            )
            self._simulator.eval()
            for parameter in self._simulator.parameters():
                parameter.requires_grad_(False)

        if self.ilt == "pyilt":
            assert self._simulator is not None
            self._ilt_work_size = (self.pyilt_size, self.pyilt_size)
            self._pyilt_solver = _SimpleILTSolver(
                self._simulator,
                iterations=self.pyilt_iterations,
                verbose=self.verbose,
            )
            if self.verbose:
                print(
                    f"[litho_pipeline] pyilt: full-image optimization at "
                    f"{self.pyilt_size}x{self.pyilt_size}, "
                    f"{self.pyilt_iterations} iterations",
                    flush=True,
                )
        else:
            if self.verbose:
                print(f"[litho_pipeline] loading ILT checkpoint {self.ilt} ...", flush=True)
            self._ilt_model, self._ilt_work_size = self._load_pretrained(
                self.ilt, _ILT_SPECS[self.ilt], self._checkpoints
            )

        if self.litho == "pylitho":
            assert self._simulator is not None
            self._litho_work_size = None  # determined by input/output resolution
        else:
            if self.verbose:
                print(f"[litho_pipeline] loading lithography checkpoint {self.litho} ...", flush=True)
            self._litho_model, self._litho_work_size = self._load_pretrained(
                self.litho, _LITHO_SPECS[self.litho], self._checkpoints
            )

        if self.verbose:
            print(f"[litho_pipeline] using device: {self.device}", flush=True)

    def _load_pretrained(
        self,
        name: str,
        spec: _PretrainedSpec,
        checkpoints: Dict[str, str],
    ) -> Tuple[nn.Module, Tuple[int, int]]:
        folder = self.weights_root / f"{self.weight_dataset}_{name}"
        path = folder / spec.weight_file
        state = _read_state_dict(path)
        model = spec.cls()
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Checkpoint does not match the {name} architecture: {path}\n{exc}"
            ) from exc
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.to(self.device)
        checkpoints[name] = str(path)
        return model, (spec.image_size, spec.image_size)

    def run(self, image: Union[str, Path, Image.Image, np.ndarray], invert_input = False) -> InferenceResult:
        """
        Run the full pipeline on one input layout image.
        
        invert_input:
            Invert the grayscale image before binarization.  Use this for
            black-feature-on-white images; LithoBench expects white features on a
            black background.
        """
        total_start = time.perf_counter()
        gray = _load_image(image)
        if gray.ndim != 2 or gray.size == 0:
            raise ValueError("Input image is empty or not a valid 2D grayscale image.")
        if invert_input:
            gray = 1.0 - gray
        input_h, input_w = gray.shape

        if self.binarize_target:
            target_np = (gray >= MASK_THRESHOLD).astype(np.float32)
        else:
            target_np = gray.astype(np.float32)

        target_tensor = torch.from_numpy(target_np).to(
            device=self.device, dtype=REALTYPE
        )[None, None]

        # ------------------------- mask optimization -------------------------
        ilt_start = time.perf_counter()
        if self.ilt == "pyilt":
            assert self._pyilt_solver is not None
            work_target = _resize_nearest(
                target_tensor, (self.pyilt_size, self.pyilt_size)
            )
            mask_work = self._pyilt_solver.solve(work_target[0, 0])
            self._pyilt_last_info = dict(self._pyilt_solver.last_info)
            mask_work = mask_work.clamp(0.0, 1.0)
        else:
            assert self._ilt_model is not None and self._ilt_work_size is not None
            work_target = _resize_nearest(target_tensor, self._ilt_work_size)
            with torch.no_grad():
                output = self._ilt_model(work_target)
            if not torch.is_tensor(output):
                raise RuntimeError(f"{self.ilt} did not return a tensor.")
            if output.ndim != 4 or output.shape[0] != 1 or output.shape[1] != 1:
                raise RuntimeError(
                    f"{self.ilt} returned an unexpected shape "
                    f"{tuple(output.shape)}; expected 1x1xHxW."
                )
            mask_work = output[0, 0].clamp(0.0, 1.0)
            work_target = None  # not needed anymore
        ilt_seconds = time.perf_counter() - ilt_start

        # Threshold at the native ILT resolution, as in the reference evaluation.
        mask_binary_work = mask_work >= MASK_THRESHOLD
        ilt_work_h, ilt_work_w = mask_work.shape[-2:]

        # ---------------------- lithography simulation ----------------------
        litho_start = time.perf_counter()
        if self.litho == "pylitho":
            assert self._simulator is not None
            sim_h, sim_w = input_h, input_w
            mask_for_sim = _resize_binary(mask_binary_work, (sim_h, sim_w))
            with torch.no_grad():
                aerial_work, resist_work = self._simulator.nominal(
                    mask_for_sim.to(self.device)
                )
        else:
            assert self._litho_model is not None and self._litho_work_size is not None
            sim_h, sim_w = self._litho_work_size
            mask_for_sim = _resize_binary(mask_binary_work, (sim_h, sim_w))
            mask_batch = mask_for_sim.to(device=self.device, dtype=REALTYPE)[
                None, None
            ]
            with torch.no_grad():
                output = self._litho_model(mask_batch)
            if not isinstance(output, (tuple, list)) or len(output) != 2:
                raise RuntimeError(
                    f"{self.litho} should return two tensors (aerial, resist)."
                )
            aerial_work, resist_work = output
            if (
                aerial_work.ndim != 4
                or resist_work.ndim != 4
                or aerial_work.shape[0] != 1
            ):
                raise RuntimeError(
                    f"{self.litho} returned unexpected shapes: "
                    f"aerial={tuple(aerial_work.shape)}, "
                    f"resist={tuple(resist_work.shape)}"
                )
            aerial_work = aerial_work[0, 0]
            resist_work = resist_work[0, 0]
        litho_seconds = time.perf_counter() - litho_start

        # ---------------------- resize to user resolution -------------------
        output_hw = (input_h, input_w)
        mask_soft = _resize_soft(mask_work[None, None], output_hw)[0, 0]
        mask_binary = _resize_binary(mask_binary_work, output_hw)
        aerial = _resize_soft(aerial_work[None, None], output_hw)[0, 0].clamp(0.0, 1.0)
        resist = _resize_soft(resist_work[None, None], output_hw)[0, 0].clamp(0.0, 1.0)
        printed = resist >= MASK_THRESHOLD

        mask_soft_np = mask_soft.detach().to("cpu").numpy().astype(np.float32)
        mask_binary_np = mask_binary.detach().to("cpu").numpy().astype(np.uint8)
        aerial_np = aerial.detach().to("cpu").numpy().astype(np.float32)
        resist_np = resist.detach().to("cpu").numpy().astype(np.float32)
        printed_np = printed.detach().to("cpu").numpy().astype(np.uint8)

        total_seconds = time.perf_counter() - total_start
        info: Dict[str, Any] = {
            "ilt_model": self.ilt,
            "litho_model": self.litho,
            "dataset": self.dataset,
            "checkpoint_dataset": self.weight_dataset,
            "device": str(self.device),
            "input_size_hw": [input_h, input_w],
            "output_size_hw": [input_h, input_w],
            "ilt_work_size_hw": [int(ilt_work_h), int(ilt_work_w)],
            "litho_work_size_hw": [int(sim_h), int(sim_w)],
            "binarized_target": self.binarize_target,
            "inverted_input": invert_input,
            "mask_threshold": MASK_THRESHOLD,
            "checkpoints": dict(self._checkpoints),
            "timings_seconds": {
                "ilt": ilt_seconds,
                "litho": litho_seconds,
                "total": total_seconds,
            },
            "pyilt": dict(self._pyilt_last_info) if self.ilt == "pyilt" else None,
        }
        if self.ilt == "pyilt":
            info["pyilt"]["size_hw"] = [self.pyilt_size, self.pyilt_size]
        return InferenceResult(
            mask=mask_soft_np,
            mask_binary=mask_binary_np,
            aerial=aerial_np,
            resist=resist_np,
            printed=printed_np,
            target=target_np,
            info=info,
        )

    def run_and_save(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        output_dir: Union[str, Path],
        *,
        invert_input: bool = False,
        prefix: str = "result",
        save_soft: bool = False,
    ) -> Tuple[InferenceResult, Dict[str, Path]]:
        result = self.run(image, invert_input)
        files = result.save(output_dir, prefix=prefix, save_soft=save_soft)
        return result, files


def infer(
    image: Union[str, Path, Image.Image, np.ndarray],
    *,
    ilt: str = "NeuralILT",
    litho: str = "DOINN",
    dataset: str = "MetalSet",
    device: Union[str, torch.device, None] = "auto",
    weights_root: Optional[Union[str, Path]] = None,
    lithobench_root: Optional[Union[str, Path]] = None,
    pyilt_size: int = 1024,
    pyilt_iterations: int = 50,
    binarize_target: bool = True,
    invert_input: bool = False,
    verbose: bool = False,
) -> InferenceResult:
    """One-shot convenience wrapper around :class:`LithoPipeline`.

    Use the class directly if the same models are used for several images.
    """
    pipeline = LithoPipeline(
        ilt=ilt,
        litho=litho,
        dataset=dataset,
        device=device,
        weights_root=weights_root,
        lithobench_root=lithobench_root,
        pyilt_size=pyilt_size,
        pyilt_iterations=pyilt_iterations,
        binarize_target=binarize_target,
        verbose=verbose,
    )
    return pipeline.run(image, invert_input)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a lithography mask and simulated result from a layout image "
            "using LithoBench pretrained models or the pyilt/pylitho references."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", help="input layout image (PNG/JPG/TIFF/BMP, ...)")
    parser.add_argument(
        "-o",
        "--output-dir",
        default="outputs",
        help="output directory; file names use the input image stem as prefix",
    )
    parser.add_argument(
        "--ilt",
        default="NeuralILT",
        help=f"mask optimization model: {', '.join(ILT_MODELS)} (case-insensitive)",
    )
    parser.add_argument(
        "--litho",
        default="DOINN",
        help=f"lithography simulation model: {', '.join(LITHO_MODELS)} (case-insensitive)",
    )
    parser.add_argument(
        "--dataset",
        default="MetalSet",
        help=(
            "dataset/checkpoint selection: MetalSet, ViaSet, StdMetal, StdContact. "
            "StdMetal reuses MetalSet weights and StdContact reuses ViaSet weights."
        ),
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="inference device: auto, cpu, cuda, or cuda:N",
    )
    parser.add_argument(
        "--lithobench-root",
        default=None,
        help=(
            "LithoBench checkout root (default: lithobench resolved relative to "
            "this script, independent of the current working directory)"
        ),
    )
    parser.add_argument(
        "--weights-root",
        default=None,
        help="pretrained checkpoint directory (default: <lithobench-root>/saved)",
    )
    parser.add_argument(
        "--pyilt-size",
        type=int,
        default=1024,
        help="square working resolution used by pyilt",
    )
    parser.add_argument(
        "--pyilt-iterations",
        type=int,
        default=50,
        help="number of Adam iterations used by pyilt",
    )
    parser.add_argument(
        "--save-soft",
        action="store_true",
        help="also save continuous <prefix>_mask_soft.png and <prefix>_resist_soft.png",
    )
    parser.add_argument(
        "--no-binarize-target",
        action="store_true",
        help="do not threshold the input image at 0.5 before mask optimization",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help="invert the input grayscale image (for black features on white)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print checkpoint loading details and pyilt iteration progress",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.is_file():
        parser.error(f"input image does not exist: {input_path}")

    try:
        pipeline = LithoPipeline(
            ilt=args.ilt,
            litho=args.litho,
            dataset=args.dataset,
            device=args.device,
            weights_root=args.weights_root,
            lithobench_root=args.lithobench_root,
            pyilt_size=args.pyilt_size,
            pyilt_iterations=args.pyilt_iterations,
            binarize_target=not args.no_binarize_target,
            verbose=args.verbose,
        )
        print(
            f"ILT: {pipeline.ilt} | Litho: {pipeline.litho} | "
            f"Dataset: {pipeline.dataset} | Device: {pipeline.device}",
            flush=True,
        )
        result = pipeline.run(input_path, args.invert)
        files = result.save(
            args.output_dir, prefix=input_path.stem, save_soft=args.save_soft
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    info = result.info
    print(
        f"Input/output size: {info['input_size_hw'][0]}x{info['input_size_hw'][1]} | "
        f"ILT working size: {info['ilt_work_size_hw'][0]}x{info['ilt_work_size_hw'][1]} | "
        f"simulation size: {info['litho_work_size_hw'][0]}x{info['litho_work_size_hw'][1]}"
    )
    if info.get("pyilt"):
        print(
            f"pyilt: {info['pyilt']['iterations']} iterations, "
            f"best loss={info['pyilt']['best_loss']:.4f}"
        )
    print(f"Elapsed: {info['timings_seconds']['total']:.2f}s")
    print("Saved:")
    for label, path in files.items():
        print(f"  {label:12s} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
