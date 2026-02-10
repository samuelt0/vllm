#!/usr/bin/env python3
"""
Memory Bandwidth Profiler for vLLM silu_and_mul Kernel.

Profiles the silu_and_mul kernel with L2 cache clearing to get accurate
memory bandwidth measurements. The kernel performs:
    out = silu(x[..., :d]) * x[..., d:]

where x is the input tensor with shape [..., 2*d] containing the gate and up
projections concatenated, and d is the hidden dimension.

Usage:
    # Basic run with default params (1024 tokens, 3072 hidden dim)
    python scripts/profile_silu_and_mul_bandwidth.py

    # Custom parameters
    python scripts/profile_silu_and_mul_bandwidth.py --tokens 4096 --hidden-dim 4096

    # Without L2 cache clearing (for comparison)
    python scripts/profile_silu_and_mul_bandwidth.py --no-clear-cache

    # With nsys profiling
    nsys profile -o silu_and_mul python scripts/profile_silu_and_mul_bandwidth.py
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
class SiluAndMulBytes:
    """Memory traffic breakdown for silu_and_mul kernel.

    The silu_and_mul kernel performs: out = silu(x[..., :d]) * x[..., d:]
    - Reads: input tensor (contains gate and up projections concatenated)
    - Writes: output tensor
    """

    input_bytes: int  # tokens x 2 x hidden_dim x dtype_size (read input)
    output_bytes: int  # tokens x hidden_dim x dtype_size (write output)

    @property
    def total_read_bytes(self) -> int:
        return self.input_bytes

    @property
    def total_write_bytes(self) -> int:
        return self.output_bytes

    @property
    def total_bytes(self) -> int:
        return self.total_read_bytes + self.total_write_bytes


def calculate_silu_and_mul_bytes(
    tokens: int, hidden_dim: int, dtype_size: int = 2
) -> SiluAndMulBytes:
    """Calculate memory traffic for silu_and_mul kernel.

    Args:
        tokens: Number of tokens
        hidden_dim: Hidden dimension (d, not 2*d)
        dtype_size: Size of each element in bytes (2 for bf16)

    Returns:
        SiluAndMulBytes with detailed memory traffic breakdown
    """
    # Input has shape [tokens, 2 * hidden_dim] (gate + up concatenated)
    input_bytes = tokens * 2 * hidden_dim * dtype_size
    # Output has shape [tokens, hidden_dim]
    output_bytes = tokens * hidden_dim * dtype_size

    return SiluAndMulBytes(
        input_bytes=input_bytes,
        output_bytes=output_bytes,
    )


# --- Single Kernel Profile ---


@dataclass
class ProfileResult:
    """Results from kernel profiling."""

    times_ms: list[float]
    bytes_info: SiluAndMulBytes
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


def profile_silu_and_mul_kernel(
    tokens: int,
    hidden_dim: int,
    warmup_iters: int = 5,
    profile_iters: int = 100,
    clear_cache: bool = True,
    peak_gbs: float = GPU_PEAK_BANDWIDTH["B200"],
    dtype: torch.dtype = torch.bfloat16,
) -> ProfileResult:
    """Profile the silu_and_mul kernel.

    Args:
        tokens: Number of tokens
        hidden_dim: Hidden dimension (d, not 2*d)
        warmup_iters: Number of warmup iterations (no timing)
        profile_iters: Number of profiled iterations
        clear_cache: Whether to clear L2 cache before each iteration
        peak_gbs: Peak GPU bandwidth for efficiency calculation
        dtype: Data type for tensors

    Returns:
        ProfileResult with timing statistics and bandwidth calculations
    """
    dtype_size = torch.finfo(dtype).bits // 8

    # Allocate tensors
    # Input has shape [tokens, 2 * hidden_dim] containing gate and up projections
    input_tensor = torch.randn(tokens, 2 * hidden_dim, dtype=dtype, device="cuda")
    # Output has shape [tokens, hidden_dim]
    output_tensor = torch.empty(tokens, hidden_dim, dtype=dtype, device="cuda")

    # Calculate expected bytes
    bytes_info = calculate_silu_and_mul_bytes(
        tokens=tokens, hidden_dim=hidden_dim, dtype_size=dtype_size
    )

    # Warmup (without L2 clearing to let caches warm up)
    for _ in range(warmup_iters):
        torch.ops._C.silu_and_mul(output_tensor, input_tensor)
    torch.cuda.synchronize()

    # Profile with CUDA events
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times_ms = []

    for _ in range(profile_iters):
        if clear_cache:
            clear_l2_cache()

        start.record()
        torch.ops._C.silu_and_mul(output_tensor, input_tensor)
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

    print("=" * 74)
    print("silu_and_mul Kernel Memory Bandwidth Profile")
    print("=" * 74)
    print()
    print("Configuration:")
    print(f"  Tokens:          {tokens}")
    print(f"  Hidden dim (d):  {hidden_dim}")
    print(f"  Input size:      [{tokens}, {2 * hidden_dim}] (gate + up)")
    print(f"  Output size:     [{tokens}, {hidden_dim}]")
    print(f"  Data type:       {dtype} ({dtype_size} bytes/element)")
    print()
    print("Operation: out = silu(x[..., :d]) * x[..., d:]")
    print()
    print("Memory Traffic:")
    b = result.bytes_info
    print(
        f"  Read input:      {format_bytes(b.input_bytes):>12} "
        f"(tokens x 2 x hidden_dim x {dtype_size})"
    )
    print(
        f"  Write output:    {format_bytes(b.output_bytes):>12} "
        f"(tokens x hidden_dim x {dtype_size})"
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
        description="Profile memory bandwidth for vLLM silu_and_mul kernel"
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
        help="Number of tokens",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=3072,
        help="Hidden dimension (d, not 2*d)",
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

    # Override peak bandwidth if GPU specified
    if args.gpu:
        args.peak_bandwidth = GPU_PEAK_BANDWIDTH[args.gpu]

    clear_cache = not args.no_clear_cache

    # Effective tokens = batch_size * tokens
    effective_tokens = args.batch_size * args.tokens

    # Load vLLM ops
    import vllm._custom_ops  # noqa: F401

    print(f"Profiling vLLM silu_and_mul kernel...")
    print(
        f"  Batch size: {args.batch_size}, Tokens: {args.tokens}, "
        f"Effective tokens: {effective_tokens}"
    )
    print(f"  Hidden dim: {args.hidden_dim}")
    print(f"  Clear L2 cache: {clear_cache}")
    print()

    result = profile_silu_and_mul_kernel(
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
