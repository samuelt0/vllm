#!/usr/bin/env python3
"""
Memory Bandwidth Profiler for vLLM scaled_fp4_quant Kernel.

Profiles the scaled_fp4_quant (cvt_fp16_to_fp4) kernel with L2 cache clearing
to get accurate memory bandwidth measurements. The kernel quantizes bf16/fp16
input to FP4 (E2M1) format with per-16-element block scaling.

Usage:
    # Basic run with default params (1024 tokens, 3072 hidden dim)
    python scripts/profile_fp4_quant_bandwidth.py

    # Custom parameters
    python scripts/profile_fp4_quant_bandwidth.py --tokens 4096 --hidden-dim 4096

    # Without L2 cache clearing (for comparison)
    python scripts/profile_fp4_quant_bandwidth.py --no-clear-cache

    # With nsys profiling
    nsys profile -o fp4_quant python scripts/profile_fp4_quant_bandwidth.py
"""

import argparse
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

# Ensure we use pip-installed vllm (with compiled _C extension), not local repo
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path = [p for p in sys.path if not p.startswith(_REPO_ROOT) or p.startswith(_REPO_ROOT + "/scripts")]

import torch

# GPU peak bandwidth dictionary (GB/s)
GPU_PEAK_BANDWIDTH = {
    "B200": 8000,  # ~8 TB/s
    "H100": 3350,  # 3.35 TB/s HBM3
    "A100": 2039,  # 2.0 TB/s HBM2e (80GB variant)
}


def round_up(x: int, y: int) -> int:
    """Round x up to the nearest multiple of y."""
    return ((x + y - 1) // y) * y


# --- L2 Cache Clearing ---


def clear_l2_cache(size_mb: int = 128):
    """Clear L2 cache by allocating and memset'ing a large buffer.

    This technique is from NVIDIA nvbench. By allocating a buffer larger than
    the L2 cache and filling it with zeros, we evict any cached data from
    previous kernel runs, ensuring the next kernel starts with a cold cache.

    Args:
        size_mb: Size of scratch buffer in MB. B200 has ~96MB L2, so 128MB
            is used by default to ensure full eviction.
    """
    size_bytes = size_mb * 1024 * 1024
    scratch = torch.empty(size_bytes, dtype=torch.uint8, device="cuda")
    scratch.zero_()  # cudaMemset fills L2 with this data, evicting old cached data
    torch.cuda.synchronize()
    del scratch


# --- Bandwidth Calculation ---


@dataclass
class Fp4QuantBytes:
    """Memory traffic breakdown for scaled_fp4_quant kernel.

    The scaled_fp4_quant kernel quantizes bf16/fp16 to FP4 (E2M1):
    - Reads: input tensor (bf16)
    - Writes: output tensor (packed FP4, 2 values per uint8)
    - Writes: scale factors (fp8_e4m3 packed in int32 with swizzled layout)
    """

    input_bytes: int  # tokens x hidden_dim x 2 (read bf16 input)
    output_bytes: int  # tokens x hidden_dim / 2 (write packed FP4)
    scale_bytes: int  # rounded_m x rounded_n / 4 x 4 (write scales)

    @property
    def total_read_bytes(self) -> int:
        return self.input_bytes

    @property
    def total_write_bytes(self) -> int:
        return self.output_bytes + self.scale_bytes

    @property
    def total_bytes(self) -> int:
        return self.total_read_bytes + self.total_write_bytes


def calculate_fp4_quant_bytes(
    tokens: int, hidden_dim: int, dtype_size: int = 2
) -> Fp4QuantBytes:
    """Calculate memory traffic for scaled_fp4_quant kernel.

    Args:
        tokens: Number of tokens (m dimension)
        hidden_dim: Hidden dimension (n dimension)
        dtype_size: Size of input element in bytes (2 for bf16)

    Returns:
        Fp4QuantBytes with detailed memory traffic breakdown
    """
    # Input: [tokens, hidden_dim] bf16
    input_bytes = tokens * hidden_dim * dtype_size

    # Output: [tokens, hidden_dim // 2] uint8 (2 FP4 values packed per byte)
    output_bytes = tokens * hidden_dim // 2

    # Scale factors with swizzled layout:
    # - One scale per 16 elements along hidden_dim
    # - Rows rounded up to 128
    # - Scale columns rounded up to multiple of 4, then packed as int32
    rounded_m = round_up(tokens, 128)
    scale_n = hidden_dim // 16  # one fp8 scale per 16 elements
    rounded_n = round_up(scale_n, 4)
    # Each int32 holds 4 fp8 scales
    scale_bytes = rounded_m * (rounded_n // 4) * 4

    return Fp4QuantBytes(
        input_bytes=input_bytes,
        output_bytes=output_bytes,
        scale_bytes=scale_bytes,
    )


# --- Single Kernel Profile ---


@dataclass
class ProfileResult:
    """Results from kernel profiling."""

    times_ms: list[float]
    bytes_info: Fp4QuantBytes
    peak_gbs: float

    @property
    def mean_ms(self) -> float:
        return statistics.mean(self.times_ms)

    @property
    def std_ms(self) -> float:
        return statistics.stdev(self.times_ms) if len(self.times_ms) > 1 else 0.0

    @property
    def min_ms(self) -> float:
        return min(self.times_ms)

    @property
    def max_ms(self) -> float:
        return max(self.times_ms)

    @property
    def bandwidth_gbs(self) -> float:
        """Calculate bandwidth in GB/s from mean time."""
        time_s = self.mean_ms / 1000.0
        return self.bytes_info.total_bytes / time_s / 1e9 if time_s > 0 else 0.0

    @property
    def efficiency_pct(self) -> float:
        """Bandwidth efficiency as percentage of peak."""
        return (self.bandwidth_gbs / self.peak_gbs * 100) if self.peak_gbs > 0 else 0.0


def profile_fp4_quant_kernel(
    tokens: int,
    hidden_dim: int,
    warmup_iters: int = 5,
    profile_iters: int = 100,
    clear_cache: bool = True,
    peak_gbs: float = GPU_PEAK_BANDWIDTH["B200"],
    dtype: torch.dtype = torch.bfloat16,
) -> ProfileResult:
    """Profile the scaled_fp4_quant kernel.

    Args:
        tokens: Number of tokens (m dimension)
        hidden_dim: Hidden dimension (n dimension), must be multiple of 16
        warmup_iters: Number of warmup iterations (no timing)
        profile_iters: Number of profiled iterations
        clear_cache: Whether to clear L2 cache before each iteration
        peak_gbs: Peak GPU bandwidth for efficiency calculation
        dtype: Data type for input tensor (bf16 or fp16)

    Returns:
        ProfileResult with timing statistics and bandwidth calculations
    """
    assert hidden_dim % 16 == 0, "hidden_dim must be multiple of 16"
    dtype_size = torch.finfo(dtype).bits // 8

    # Allocate tensors
    m, n = tokens, hidden_dim

    # Input tensor [m, n] bf16
    input_tensor = torch.randn(m, n, dtype=dtype, device="cuda")

    # Output tensor [m, n // 2] uint8 (packed FP4)
    output = torch.empty(m, n // 2, dtype=torch.uint8, device="cuda")

    # Input scale factor (global scale)
    input_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    # Output scale tensor with swizzled layout
    # rounded_m x (rounded_n // 4) stored as int32
    rounded_m = round_up(m, 128)
    scale_n = n // 16  # one scale per 16 elements
    rounded_n = round_up(scale_n, 4)
    output_scale = torch.empty(rounded_m, rounded_n // 4, dtype=torch.int32, device="cuda")

    # Calculate expected bytes
    bytes_info = calculate_fp4_quant_bytes(
        tokens=tokens, hidden_dim=hidden_dim, dtype_size=dtype_size
    )

    # Warmup (without L2 clearing to let caches warm up)
    for _ in range(warmup_iters):
        torch.ops._C.scaled_fp4_quant(output, input_tensor, output_scale, input_scale)
    torch.cuda.synchronize()

    # Profile with CUDA events
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times_ms = []

    for _ in range(profile_iters):
        if clear_cache:
            clear_l2_cache()

        start.record()
        torch.ops._C.scaled_fp4_quant(output, input_tensor, output_scale, input_scale)
        end.record()
        torch.cuda.synchronize()

        elapsed_ms = start.elapsed_time(end)
        times_ms.append(elapsed_ms)

    return ProfileResult(times_ms=times_ms, bytes_info=bytes_info, peak_gbs=peak_gbs)


def format_bytes(num_bytes: int) -> str:
    """Format bytes as human-readable string."""
    if num_bytes >= 1e9:
        return f"{num_bytes / 1e9:.2f} GB"
    elif num_bytes >= 1e6:
        return f"{num_bytes / 1e6:.2f} MB"
    elif num_bytes >= 1e3:
        return f"{num_bytes / 1e3:.2f} KB"
    else:
        return f"{num_bytes} B"


def print_report(
    result: ProfileResult,
    tokens: int,
    hidden_dim: int,
    clear_cache: bool,
    profile_iters: int,
    dtype: torch.dtype,
):
    """Print formatted profiling report."""
    dtype_size = torch.finfo(dtype).bits // 8
    cache_status = "L2 cache cleared" if clear_cache else "L2 cache warm"

    # Calculate scale tensor dimensions for display
    rounded_m = round_up(tokens, 128)
    scale_n = hidden_dim // 16
    rounded_n = round_up(scale_n, 4)

    print("=" * 74)
    print("scaled_fp4_quant Kernel Memory Bandwidth Profile")
    print("=" * 74)
    print()
    print("Configuration:")
    print(f"  Tokens (m):      {tokens}")
    print(f"  Hidden dim (n):  {hidden_dim}")
    print(f"  Total elements:  {tokens * hidden_dim:,}")
    print(f"  Input type:      {dtype} ({dtype_size} bytes/element)")
    print(f"  Output type:     FP4 (E2M1, packed 2 per byte)")
    print()
    print("Tensor Shapes:")
    print(f"  input:         [{tokens}, {hidden_dim}] {dtype}")
    print(f"  output:        [{tokens}, {hidden_dim // 2}] uint8 (packed FP4)")
    print(f"  output_scale:  [{rounded_m}, {rounded_n // 4}] int32 (swizzled fp8 scales)")
    print()
    print("Operation: Quantize bf16 to FP4 with per-16-element block scaling")
    print()
    print("Memory Traffic:")
    b = result.bytes_info
    print(
        f"  Read input:      {format_bytes(b.input_bytes):>12} "
        f"(tokens x hidden_dim x {dtype_size})"
    )
    print(
        f"  Write output:    {format_bytes(b.output_bytes):>12} "
        f"(tokens x hidden_dim / 2)"
    )
    print(
        f"  Write scales:    {format_bytes(b.scale_bytes):>12} "
        f"({rounded_m} x {rounded_n // 4} x 4)"
    )
    print(f"  ------------------------------------")
    print(f"  Total read:      {format_bytes(b.total_read_bytes):>12}")
    print(f"  Total write:     {format_bytes(b.total_write_bytes):>12}")
    print(f"  Total:           {format_bytes(b.total_bytes):>12}")
    print()
    print(f"Timing ({profile_iters} iterations, {cache_status}):")
    print(f"  Mean:  {result.mean_ms:.4f} ms")
    print(f"  Std:   {result.std_ms:.4f} ms")
    print(f"  Min:   {result.min_ms:.4f} ms")
    print(f"  Max:   {result.max_ms:.4f} ms")
    print()
    print("Bandwidth:")
    print(
        f"  {result.bandwidth_gbs:.1f} GB/s "
        f"({result.efficiency_pct:.1f}% of {result.peak_gbs:.0f} GB/s peak)"
    )
    print("=" * 74)


# --- Main ---


def main():
    parser = argparse.ArgumentParser(
        description="Profile memory bandwidth for vLLM scaled_fp4_quant kernel"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size (multiplies tokens)",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        default=1024,
        help="Number of tokens (m dimension)",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=3072,
        help="Hidden dimension (n dimension), must be multiple of 16",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Number of warmup iterations",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=100,
        help="Number of profiling iterations",
    )
    parser.add_argument(
        "--no-clear-cache",
        action="store_true",
        help="Disable L2 cache clearing (for comparison)",
    )
    parser.add_argument(
        "--peak-bandwidth",
        type=float,
        default=GPU_PEAK_BANDWIDTH["B200"],
        help="Peak GPU memory bandwidth in GB/s",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        choices=list(GPU_PEAK_BANDWIDTH.keys()),
        help="Select GPU type for peak bandwidth (overrides --peak-bandwidth)",
    )

    args = parser.parse_args()

    # Validate hidden_dim is multiple of 16
    if args.hidden_dim % 16 != 0:
        parser.error("--hidden-dim must be a multiple of 16")

    # Override peak bandwidth if GPU specified
    if args.gpu:
        args.peak_bandwidth = GPU_PEAK_BANDWIDTH[args.gpu]

    clear_cache = not args.no_clear_cache

    # Effective tokens = batch_size * tokens
    effective_tokens = args.batch_size * args.tokens

    # Load vLLM ops
    import vllm._custom_ops  # noqa: F401

    print(f"Profiling vLLM scaled_fp4_quant kernel...")
    print(
        f"  Batch size: {args.batch_size}, Tokens: {args.tokens}, "
        f"Effective tokens: {effective_tokens}"
    )
    print(f"  Hidden dim: {args.hidden_dim}")
    print(f"  Clear L2 cache: {clear_cache}")
    print()

    result = profile_fp4_quant_kernel(
        tokens=effective_tokens,
        hidden_dim=args.hidden_dim,
        warmup_iters=args.warmup,
        profile_iters=args.iters,
        clear_cache=clear_cache,
        peak_gbs=args.peak_bandwidth,
    )

    print_report(
        result=result,
        tokens=effective_tokens,
        hidden_dim=args.hidden_dim,
        clear_cache=clear_cache,
        profile_iters=args.iters,
        dtype=torch.bfloat16,
    )


if __name__ == "__main__":
    main()
