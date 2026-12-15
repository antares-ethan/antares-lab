"""Sink-aware asymmetric KV-cache quantization (KIVI + Attention Sink + Recent Window).

Implements training-free, bit-packed grouped asymmetric affine quantization tailored to
Transformer KV-cache activation structure:
  - **Keys**: per-channel grouped quantization along the sequence axis so persistent
    channel outliers do not crush low-magnitude channels into a single bin.
  - **Values**: per-token grouped quantization along the head dimension, matching
    token-level magnitude variance.
  - **Attention Sinks & Local Recent Window**: exact FP16 preservation of prefix sink
    tokens ``[:num_sink_tokens]`` and trailing recent tokens ``[-recent_window:]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import torch
import torch.nn.functional as F

QuantBits = Literal[2, 4, 8]
QuantAxis = Literal["channel", "token"]


@dataclass(frozen=True)
class KVQuantConfig:
    """Configuration for sink-aware asymmetric KV-cache quantization."""

    bits: QuantBits = 4
    group_size: int = 32
    num_sink_tokens: int = 4
    recent_window: int = 32
    key_quant_axis: QuantAxis = "channel"
    value_quant_axis: QuantAxis = "token"
    pack_bits: bool = True
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.bits not in (2, 4, 8):
            raise ValueError(f"bits must be one of (2, 4, 8), got {self.bits}.")
        if self.group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {self.group_size}.")
        if self.num_sink_tokens < 0:
            raise ValueError(f"num_sink_tokens must be >= 0, got {self.num_sink_tokens}.")
        if self.recent_window < 0:
            raise ValueError(f"recent_window must be >= 0, got {self.recent_window}.")
        if self.key_quant_axis not in ("channel", "token"):
            raise ValueError(
                f"key_quant_axis must be 'channel' or 'token', got {self.key_quant_axis!r}."
            )
        if self.value_quant_axis not in ("channel", "token"):
            raise ValueError(
                f"value_quant_axis must be 'channel' or 'token', got {self.value_quant_axis!r}."
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "bits": self.bits,
            "group_size": self.group_size,
            "num_sink_tokens": self.num_sink_tokens,
            "recent_window": self.recent_window,
            "key_quant_axis": self.key_quant_axis,
            "value_quant_axis": self.value_quant_axis,
            "pack_bits": self.pack_bits,
            "enabled": self.enabled,
        }


def pack_uint_tensor(q: torch.Tensor, bits: QuantBits) -> torch.Tensor:
    """Bit-pack unsigned integer codes in ``[0, 2**bits - 1]`` along the last axis into ``uint8``.

    - ``bits == 8``: 1 value per byte (contiguous ``uint8``).
    - ``bits == 4``: 2 values per byte (low nibble first).
    - ``bits == 2``: 4 values per byte (LSB-first, 2 bits per value).

    Handles arbitrary non-divisible trailing lengths via zero-padding on the last axis.
    Pass the original last-dimension size to :func:`unpack_uint_tensor` for exact recovery.
    """
    if bits not in (2, 4, 8):
        raise ValueError(f"bits must be one of (2, 4, 8), got {bits}.")
    if q.ndim < 1:
        raise ValueError(f"Expected tensor with ndim >= 1, got shape {tuple(q.shape)}.")

    codes = q.to(torch.uint8)
    last_dim = codes.shape[-1]
    if last_dim == 0 or bits == 8:
        return codes.contiguous()

    vals_per_byte = 8 // bits
    pad = (vals_per_byte - (last_dim % vals_per_byte)) % vals_per_byte
    if pad > 0:
        codes = F.pad(codes, (0, pad), value=0)

    prefix_shape = codes.shape[:-1]
    grouped = codes.reshape(*prefix_shape, -1, vals_per_byte)

    if bits == 4:
        low = grouped[..., 0] & 0x0F
        high = (grouped[..., 1] & 0x0F) << 4
        return (low | high).contiguous()

    # bits == 2: 4 values per byte
    v0 = grouped[..., 0] & 0x03
    v1 = (grouped[..., 1] & 0x03) << 2
    v2 = (grouped[..., 2] & 0x03) << 4
    v3 = (grouped[..., 3] & 0x03) << 6
    return (v0 | v1 | v2 | v3).contiguous()


def unpack_uint_tensor(
    packed: torch.Tensor,
    bits: QuantBits,
    orig_last_dim: int,
) -> torch.Tensor:
    """Unpack a bit-packed ``uint8`` tensor back into exact unsigned codes in ``[0, 2**bits - 1]``."""
    if bits not in (2, 4, 8):
        raise ValueError(f"bits must be one of (2, 4, 8), got {bits}.")
    if packed.ndim < 1:
        raise ValueError(f"Expected packed tensor with ndim >= 1, got shape {tuple(packed.shape)}.")
    if orig_last_dim < 0:
        raise ValueError(f"orig_last_dim must be >= 0, got {orig_last_dim}.")

    prefix_shape = packed.shape[:-1]
    if orig_last_dim == 0:
        return packed.new_empty((*prefix_shape, 0), dtype=torch.uint8)

    raw = packed.to(torch.uint8)
    if bits == 8:
        return raw[..., :orig_last_dim].contiguous()

    if bits == 4:
        low = raw & 0x0F
        high = (raw >> 4) & 0x0F
        unpacked = torch.stack((low, high), dim=-1).reshape(*prefix_shape, -1)
        return unpacked[..., :orig_last_dim].contiguous()

    # bits == 2
    v0 = raw & 0x03
    v1 = (raw >> 2) & 0x03
    v2 = (raw >> 4) & 0x03
    v3 = (raw >> 6) & 0x03
    unpacked = torch.stack((v0, v1, v2, v3), dim=-1).reshape(*prefix_shape, -1)
    return unpacked[..., :orig_last_dim].contiguous()


@dataclass(frozen=True)
class QuantizedTensor:
    """Grouped asymmetric affine quantized tensor with exact payload + metadata accounting."""

    data: torch.Tensor  # uint8 bit-packed payload (or unpacked uint8 when packed=False)
    scales: torch.Tensor  # float16 group scales
    zeros: torch.Tensor  # float16 group zero-points (min value per group)
    orig_shape: tuple[int, int, int, int]  # (B, H_kv, T, D_head)
    bits: QuantBits
    group_size: int
    axis: QuantAxis
    packed: bool = True

    @property
    def num_tokens(self) -> int:
        return int(self.orig_shape[2])

    @property
    def num_elements(self) -> int:
        return math.prod(self.orig_shape)

    def payload_bytes(self) -> int:
        return int(self.data.numel() * self.data.element_size())

    def metadata_bytes(self) -> int:
        scale_b = int(self.scales.numel() * self.scales.element_size())
        zero_b = int(self.zeros.numel() * self.zeros.element_size())
        return scale_b + zero_b

    def memory_bytes(self) -> int:
        """Exact memory footprint in bytes including packed data, FP16 scales, and FP16 zeros."""
        return self.payload_bytes() + self.metadata_bytes()

    def fp16_baseline_bytes(self) -> int:
        return self.num_elements * 2

    def compression_ratio(self) -> float:
        mem = self.memory_bytes()
        if mem == 0:
            return 1.0
        return self.fp16_baseline_bytes() / float(mem)

    def effective_bits_per_elem(self) -> float:
        elems = self.num_elements
        if elems == 0:
            return 0.0
        return (self.memory_bytes() * 8.0) / float(elems)


@dataclass(frozen=True)
class QuantizedKVBlock:
    """Three-segment KV storage: FP16 attention sinks + quantized middle + FP16 recent window."""

    sink_k: torch.Tensor  # (B, H_kv, S_sink, D_head), float16
    sink_v: torch.Tensor  # (B, H_kv, S_sink, D_head), float16
    mid_k: QuantizedTensor | None
    mid_v: QuantizedTensor | None
    recent_k: torch.Tensor  # (B, H_kv, S_recent, D_head), float16
    recent_v: torch.Tensor  # (B, H_kv, S_recent, D_head), float16
    config: KVQuantConfig
    output_dtype: torch.dtype = torch.float16

    @property
    def batch_size(self) -> int:
        return int(self.sink_k.shape[0])

    @property
    def num_kv_heads(self) -> int:
        return int(self.sink_k.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.sink_k.shape[3])

    @property
    def num_sink_tokens(self) -> int:
        return int(self.sink_k.shape[2])

    @property
    def num_mid_tokens(self) -> int:
        return self.mid_k.num_tokens if self.mid_k is not None else 0

    @property
    def num_recent_tokens(self) -> int:
        return int(self.recent_k.shape[2])

    @property
    def total_tokens(self) -> int:
        return self.num_sink_tokens + self.num_mid_tokens + self.num_recent_tokens

    def memory_bytes(self) -> int:
        """Exact byte footprint across FP16 sinks, quantized middle (+ metadata), and FP16 recent."""
        fp16_bytes = (
            self.sink_k.numel() * self.sink_k.element_size()
            + self.sink_v.numel() * self.sink_v.element_size()
            + self.recent_k.numel() * self.recent_k.element_size()
            + self.recent_v.numel() * self.recent_v.element_size()
        )
        mid_bytes = 0
        if self.mid_k is not None:
            mid_bytes += self.mid_k.memory_bytes()
        if self.mid_v is not None:
            mid_bytes += self.mid_v.memory_bytes()
        return int(fp16_bytes + mid_bytes)

    def fp16_baseline_bytes(self) -> int:
        """Exact FP16 baseline bytes for storing K and V of all tokens in this block."""
        total_elems = 2 * self.batch_size * self.num_kv_heads * self.total_tokens * self.head_dim
        return int(total_elems * 2)

    def compression_ratio(self) -> float:
        mem = self.memory_bytes()
        if mem == 0:
            return 1.0
        return self.fp16_baseline_bytes() / float(mem)

    def effective_bits_per_elem(self) -> float:
        total_elems = 2 * self.batch_size * self.num_kv_heads * self.total_tokens * self.head_dim
        if total_elems == 0:
            return 0.0
        return (self.memory_bytes() * 8.0) / float(total_elems)


def _validate_kv_pair(k: torch.Tensor, v: torch.Tensor) -> None:
    if k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D (B, H_kv, S, D_head) tensors for K and V, "
            f"got K={tuple(k.shape)} and V={tuple(v.shape)}."
        )
    if k.shape != v.shape:
        raise ValueError(
            f"K and V shapes must match, got K={tuple(k.shape)} vs V={tuple(v.shape)}."
        )


def _quantize_4d_tensor(
    x: torch.Tensor,
    *,
    bits: QuantBits,
    group_size: int,
    axis: QuantAxis,
    pack_bits: bool,
) -> QuantizedTensor:
    """Grouped asymmetric affine quantization along ``channel`` (seq axis) or ``token`` (head_dim)."""
    batch_size, num_kv_heads, seq_len, head_dim = x.shape
    orig_shape = (batch_size, num_kv_heads, seq_len, head_dim)
    qmax = float((1 << bits) - 1)

    # Orient so the grouped quantization axis is always the last dimension.
    # - axis == "channel": group along seq_len -> layout (B, H_kv, D_head, T)
    # - axis == "token":   group along head_dim -> layout (B, H_kv, T, D_head)
    work = x.transpose(-2, -1).contiguous() if axis == "channel" else x.contiguous()
    work_f = work.float()
    axis_len = work_f.shape[-1]

    effective_group = (
        min(group_size, axis_len) if axis == "token" and head_dim < group_size else group_size
    )
    num_groups = math.ceil(axis_len / effective_group)
    padded_len = num_groups * effective_group
    pad = padded_len - axis_len
    if pad > 0:
        # Edge-pad with the last valid slice so partial-group amin/amax remain exact.
        pad_slice = work_f[..., -1:].expand(*work_f.shape[:-1], pad)
        work_padded = torch.cat((work_f, pad_slice), dim=-1)
    else:
        work_padded = work_f

    grouped = work_padded.reshape(*work_f.shape[:-1], num_groups, effective_group)
    xmin = grouped.amin(dim=-1, keepdim=True)
    xmax = grouped.amax(dim=-1, keepdim=True)

    # Store metadata in FP16 and quantize against the exact FP16 scale/zero that dequantize reads.
    zeros_fp16 = xmin.to(torch.float16)
    scales_fp16 = ((xmax - xmin) / qmax).to(torch.float16)

    z_f = zeros_fp16.float()
    s_f = scales_fp16.float()
    inv_s = torch.where(s_f > 0.0, 1.0 / s_f.clamp_min(1e-7), torch.zeros_like(s_f))
    codes_grouped = torch.round((grouped - z_f) * inv_s).clamp(0.0, qmax).to(torch.uint8)

    codes = codes_grouped.reshape(*work_f.shape[:-1], padded_len)[..., :axis_len].contiguous()
    payload = pack_uint_tensor(codes, bits) if pack_bits else codes

    return QuantizedTensor(
        data=payload,
        scales=scales_fp16.squeeze(-1).contiguous(),
        zeros=zeros_fp16.squeeze(-1).contiguous(),
        orig_shape=orig_shape,
        bits=bits,
        group_size=effective_group,
        axis=axis,
        packed=pack_bits,
    )


def _dequantize_4d_tensor(
    qt: QuantizedTensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Reconstruct a 4D ``(B, H_kv, T, D_head)`` tensor from a :class:`QuantizedTensor`."""
    batch_size, num_kv_heads, seq_len, head_dim = qt.orig_shape
    axis_len = seq_len if qt.axis == "channel" else head_dim
    other_dim = head_dim if qt.axis == "channel" else seq_len

    codes = unpack_uint_tensor(qt.data, qt.bits, axis_len) if qt.packed else qt.data

    num_groups = qt.scales.shape[-1]
    padded_len = num_groups * qt.group_size
    pad = padded_len - axis_len
    if pad > 0:
        codes = F.pad(codes, (0, pad), value=0)

    grouped_codes = codes.reshape(batch_size, num_kv_heads, other_dim, num_groups, qt.group_size)
    scales_f = qt.scales.float().unsqueeze(-1)
    zeros_f = qt.zeros.float().unsqueeze(-1)

    recon = grouped_codes.float() * scales_f + zeros_f
    recon = recon.reshape(batch_size, num_kv_heads, other_dim, padded_len)[..., :axis_len]
    if qt.axis == "channel":
        recon = recon.transpose(-2, -1)
    return recon.to(dtype=dtype).contiguous()


class AsymmetricKVQuantizer:
    """Sink-aware asymmetric KV-cache quantizer supporting CUDA, MPS, and CPU."""

    def __init__(self, config: KVQuantConfig | None = None) -> None:
        self.config = config if config is not None else KVQuantConfig()

    def quantize_segment(
        self,
        k_seg: torch.Tensor,
        v_seg: torch.Tensor,
    ) -> tuple[QuantizedTensor, QuantizedTensor]:
        """Quantize a contiguous KV segment (without sink/recent splitting)."""
        _validate_kv_pair(k_seg, v_seg)
        qk = _quantize_4d_tensor(
            k_seg,
            bits=self.config.bits,
            group_size=self.config.group_size,
            axis=self.config.key_quant_axis,
            pack_bits=self.config.pack_bits,
        )
        qv = _quantize_4d_tensor(
            v_seg,
            bits=self.config.bits,
            group_size=self.config.group_size,
            axis=self.config.value_quant_axis,
            pack_bits=self.config.pack_bits,
        )
        return qk, qv

    def dequantize_segment(
        self,
        qk: QuantizedTensor,
        qv: QuantizedTensor,
        *,
        dtype: torch.dtype = torch.float16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize a ``(QuantizedTensor, QuantizedTensor)`` segment pair."""
        return _dequantize_4d_tensor(qk, dtype=dtype), _dequantize_4d_tensor(qv, dtype=dtype)

    def quantize(self, k: torch.Tensor, v: torch.Tensor) -> QuantizedKVBlock:
        """Partition ``(k, v)`` into FP16 sinks, quantized middle, and FP16 recent window."""
        _validate_kv_pair(k, v)
        output_dtype = k.dtype
        seq_len = k.shape[2]

        if not self.config.enabled:
            empty_k = k[:, :, :0, :].to(torch.float16).contiguous()
            empty_v = v[:, :, :0, :].to(torch.float16).contiguous()
            return QuantizedKVBlock(
                sink_k=empty_k,
                sink_v=empty_v,
                mid_k=None,
                mid_v=None,
                recent_k=k.to(torch.float16).contiguous(),
                recent_v=v.to(torch.float16).contiguous(),
                config=self.config,
                output_dtype=output_dtype,
            )

        num_sink = min(self.config.num_sink_tokens, seq_len)
        remaining = seq_len - num_sink
        recent_len = min(self.config.recent_window, remaining)
        mid_start = num_sink
        mid_end = seq_len - recent_len

        sink_k = k[:, :, :num_sink, :].to(torch.float16).contiguous()
        sink_v = v[:, :, :num_sink, :].to(torch.float16).contiguous()
        recent_k = k[:, :, mid_end:, :].to(torch.float16).contiguous()
        recent_v = v[:, :, mid_end:, :].to(torch.float16).contiguous()

        mid_k: QuantizedTensor | None = None
        mid_v: QuantizedTensor | None = None
        if mid_end > mid_start:
            mid_k, mid_v = self.quantize_segment(
                k[:, :, mid_start:mid_end, :],
                v[:, :, mid_start:mid_end, :],
            )

        return QuantizedKVBlock(
            sink_k=sink_k,
            sink_v=sink_v,
            mid_k=mid_k,
            mid_v=mid_v,
            recent_k=recent_k,
            recent_v=recent_v,
            config=self.config,
            output_dtype=output_dtype,
        )

    def dequantize(
        self,
        block: QuantizedKVBlock,
        *,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct full ``(k, v)`` tensors from a :class:`QuantizedKVBlock`."""
        target_dtype = dtype if dtype is not None else block.output_dtype
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []

        if block.num_sink_tokens > 0:
            k_parts.append(block.sink_k.to(dtype=target_dtype))
            v_parts.append(block.sink_v.to(dtype=target_dtype))

        if block.mid_k is not None and block.mid_v is not None:
            mk, mv = self.dequantize_segment(block.mid_k, block.mid_v, dtype=target_dtype)
            k_parts.append(mk)
            v_parts.append(mv)

        if block.num_recent_tokens > 0:
            k_parts.append(block.recent_k.to(dtype=target_dtype))
            v_parts.append(block.recent_v.to(dtype=target_dtype))

        if not k_parts:
            empty_k = block.sink_k.to(dtype=target_dtype)
            empty_v = block.sink_v.to(dtype=target_dtype)
            return empty_k, empty_v

        if len(k_parts) == 1:
            return k_parts[0].contiguous(), v_parts[0].contiguous()

        return torch.cat(k_parts, dim=2).contiguous(), torch.cat(v_parts, dim=2).contiguous()


# ── Factory Presets ────────────────────────────────────────────────────────────


def fp16_baseline() -> AsymmetricKVQuantizer:
    """Reference uncompressed FP16 baseline (no quantization)."""
    return AsymmetricKVQuantizer(
        KVQuantConfig(
            bits=8,
            group_size=32,
            num_sink_tokens=0,
            recent_window=0,
            key_quant_axis="channel",
            value_quant_axis="token",
            pack_bits=True,
            enabled=False,
        )
    )


def naive_token_int4(*, group_size: int = 32, pack_bits: bool = True) -> AsymmetricKVQuantizer:
    """Naive per-token 4-bit quantization on both K and V with no sink/recent protection."""
    return AsymmetricKVQuantizer(
        KVQuantConfig(
            bits=4,
            group_size=group_size,
            num_sink_tokens=0,
            recent_window=0,
            key_quant_axis="token",
            value_quant_axis="token",
            pack_bits=pack_bits,
        )
    )


def naive_token_int2(*, group_size: int = 32, pack_bits: bool = True) -> AsymmetricKVQuantizer:
    """Naive per-token 2-bit quantization on both K and V with no sink/recent protection."""
    return AsymmetricKVQuantizer(
        KVQuantConfig(
            bits=2,
            group_size=group_size,
            num_sink_tokens=0,
            recent_window=0,
            key_quant_axis="token",
            value_quant_axis="token",
            pack_bits=pack_bits,
        )
    )


def kivi_int4(*, group_size: int = 32, pack_bits: bool = True) -> AsymmetricKVQuantizer:
    """KIVI-style asymmetric 4-bit quantization (per-channel K + per-token V), no sink window."""
    return AsymmetricKVQuantizer(
        KVQuantConfig(
            bits=4,
            group_size=group_size,
            num_sink_tokens=0,
            recent_window=0,
            key_quant_axis="channel",
            value_quant_axis="token",
            pack_bits=pack_bits,
        )
    )


def kivi_int2(*, group_size: int = 32, pack_bits: bool = True) -> AsymmetricKVQuantizer:
    """KIVI-style asymmetric 2-bit quantization (per-channel K + per-token V), no sink window."""
    return AsymmetricKVQuantizer(
        KVQuantConfig(
            bits=2,
            group_size=group_size,
            num_sink_tokens=0,
            recent_window=0,
            key_quant_axis="channel",
            value_quant_axis="token",
            pack_bits=pack_bits,
        )
    )


def sink_kivi_int4(
    *,
    group_size: int = 32,
    num_sink_tokens: int = 4,
    recent_window: int = 32,
    pack_bits: bool = True,
) -> AsymmetricKVQuantizer:
    """Sink-aware KIVI 4-bit quantization protecting prefix sinks and recent window in FP16."""
    return AsymmetricKVQuantizer(
        KVQuantConfig(
            bits=4,
            group_size=group_size,
            num_sink_tokens=num_sink_tokens,
            recent_window=recent_window,
            key_quant_axis="channel",
            value_quant_axis="token",
            pack_bits=pack_bits,
        )
    )


def sink_kivi_int2(
    *,
    group_size: int = 32,
    num_sink_tokens: int = 4,
    recent_window: int = 32,
    pack_bits: bool = True,
) -> AsymmetricKVQuantizer:
    """Flagship Sink-KIVI 2-bit quantization: per-channel K, per-token V, FP16 sinks & recent."""
    return AsymmetricKVQuantizer(
        KVQuantConfig(
            bits=2,
            group_size=group_size,
            num_sink_tokens=num_sink_tokens,
            recent_window=recent_window,
            key_quant_axis="channel",
            value_quant_axis="token",
            pack_bits=pack_bits,
        )
    )


KV_QUANT_PRESETS: dict[str, KVQuantConfig] = {
    "fp16_baseline": fp16_baseline().config,
    "naive_token_int4": naive_token_int4().config,
    "naive_token_int2": naive_token_int2().config,
    "kivi_int4": kivi_int4().config,
    "kivi_int2": kivi_int2().config,
    "sink_kivi_int4": sink_kivi_int4().config,
    "sink_kivi_int2": sink_kivi_int2().config,
}


def build_kv_quantizer(name: str, **overrides: object) -> AsymmetricKVQuantizer:
    """Build a named KV quantizer preset with optional config overrides."""
    key = name.strip().lower()
    if key not in KV_QUANT_PRESETS:
        available = ", ".join(sorted(KV_QUANT_PRESETS.keys()))
        raise ValueError(f"Unknown KV quantizer preset {name!r}. Available: {available}.")
    cfg = KV_QUANT_PRESETS[key]
    if overrides:
        # Ignore sink/recent overrides for non-sink ablation presets only if not explicitly passed
        cfg = replace(cfg, **overrides)  # type: ignore[arg-type]
    return AsymmetricKVQuantizer(cfg)
