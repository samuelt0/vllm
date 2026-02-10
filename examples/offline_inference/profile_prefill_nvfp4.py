#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Profile vLLM's prefill stage with NVFP4 quantization.

This script measures latency and memory usage for the prefill stage using:
- NVFP4 quantization (modelopt_fp4)
- Configurable input tokens (default: 4096)
- nsys and NVTX for profiling

Usage:
    # Basic profiling
    python examples/offline_inference/profile_prefill_nvfp4.py \
        --model-path nvidia/Llama-3.1-8B-Instruct-NVFP4 \
        --input-len 4096

    # With nsys profiling
    nsys profile \
        --trace-fork-before-exec=true \
        --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi \
        --capture-range-end=stop \
        --stats=true \
        -o /tmp/vllm_prefill_nvfp4_4096 \
        python examples/offline_inference/profile_prefill_nvfp4.py \
            --model-path nvidia/Llama-3.1-8B-Instruct-NVFP4 \
            --input-len 4096

    # With memory profiling
    python examples/offline_inference/profile_prefill_nvfp4.py \
        --model-path nvidia/Llama-3.1-8B-Instruct-NVFP4 \
        --input-len 4096 \
        --enable-memory-profile \
        --output-dir /tmp/vllm_profiles

    # Compare different FP4 backends
    for backend in flashinfer-cutlass flashinfer-cudnn flashinfer-trtllm; do
        VLLM_NVFP4_GEMM_BACKEND=${backend} nsys profile \
            --capture-range=cudaProfilerApi \
            --capture-range-end=stop \
            -o /tmp/vllm_prefill_nvfp4_${backend} \
            python examples/offline_inference/profile_prefill_nvfp4.py
    done

Note: Requires GPU with SM100+ (Blackwell) for nvfp4 support.
"""

import argparse
import gc
import json
import os
import time
from datetime import datetime

import torch
import torch.cuda.nvtx as nvtx

from vllm import LLM, SamplingParams


def get_gpu_memory_info():
    """Get GPU memory statistics."""
    if not torch.cuda.is_available():
        return {}

    allocated = torch.cuda.memory_allocated() / (1024**3)
    reserved = torch.cuda.memory_reserved() / (1024**3)
    max_allocated = torch.cuda.max_memory_allocated() / (1024**3)

    return {
        "allocated_gb": allocated,
        "reserved_gb": reserved,
        "max_allocated_gb": max_allocated,
    }


def generate_synthetic_token_ids(input_len: int, tokenizer) -> list[int]:
    """
    Generate synthetic token IDs of exact length.

    Returns token IDs directly to ensure exact token count.
    """
    import numpy as np

    # Generate random token IDs (avoiding special tokens)
    vocab_size = tokenizer.vocab_size
    # Use token IDs in a safe range (skip first 1000 which often have special tokens)
    token_ids = np.random.randint(1000, min(vocab_size, 30000), size=input_len)

    print(f"Generated {len(token_ids)} token IDs (target: {input_len})")

    return token_ids.tolist()


def profile_prefill_only(
    model_path: str,
    input_len: int = 4096,
    batch_size: int = 1,
    fp4_gemm_backend: str | None = None,
    enable_memory_profile: bool = False,
    output_dir: str = "/tmp/vllm_profiles",
    tp_size: int = 1,
):
    """
    Profile the prefill stage with NVFP4 quantization.

    Args:
        model_path: Path to the NVFP4 quantized model
        input_len: Number of input tokens (default: 4096)
        batch_size: Batch size (default: 1)
        fp4_gemm_backend: FP4 GEMM backend (flashinfer-cutlass, flashinfer-cudnn, flashinfer-trtllm)
        enable_memory_profile: Enable detailed memory profiling
        output_dir: Output directory for results
        tp_size: Tensor parallel size
    """
    # Set backend via environment variable if specified
    if fp4_gemm_backend:
        os.environ["VLLM_NVFP4_GEMM_BACKEND"] = fp4_gemm_backend
        print(f"Set VLLM_NVFP4_GEMM_BACKEND={fp4_gemm_backend}")

    backend_name = fp4_gemm_backend or os.environ.get("VLLM_NVFP4_GEMM_BACKEND", "auto")
    print(f"Loading model: {model_path}")
    print(f"Quantization: modelopt_fp4, Backend: {backend_name}")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Initialize vLLM with NVFP4 quantization
    # Note: enforce_eager=True and disable CUDA graphs for better NVTX marker visibility
    llm = LLM(
        model=model_path,
        quantization="modelopt_fp4",
        enforce_eager=True,  # Disable compilation for NVTX clarity
        max_model_len=input_len + 16,  # Allow for input + minimal output
        tensor_parallel_size=tp_size,
        trust_remote_code=True,
        gpu_memory_utilization=0.9,
    )

    # Get memory after model load
    mem_after_load = get_gpu_memory_info()
    print(f"Memory after model load: {mem_after_load.get('allocated_gb', 0):.2f} GB")

    # Get tokenizer for prompt generation
    tokenizer = llm.get_tokenizer()

    # Generate synthetic token IDs with exact count
    # Using token IDs directly avoids encode/decode discrepancies
    print(f"Preparing {input_len} input tokens...")
    token_ids = generate_synthetic_token_ids(input_len, tokenizer)
    # Use TokensPrompt format: dict with 'prompt_token_ids' key
    prompts = [{"prompt_token_ids": token_ids} for _ in range(batch_size)]

    # Sampling params: max_tokens=1 to minimize decode overhead
    # This ensures we're primarily measuring prefill performance
    sampling_params = SamplingParams(
        max_tokens=1,
        temperature=0,
    )

    # Warmup run
    print("Running warmup...")
    warmup_token_ids = generate_synthetic_token_ids(min(input_len, 128), tokenizer)
    _ = llm.generate([{"prompt_token_ids": warmup_token_ids}], SamplingParams(max_tokens=1, temperature=0))
    torch.cuda.synchronize()

    # Reset memory stats
    torch.cuda.reset_peak_memory_stats()
    mem_before = get_gpu_memory_info()

    # Enable memory history if requested
    if enable_memory_profile:
        print("Enabling memory profiling...")
        torch.cuda.memory._record_memory_history(max_entries=100000)

    print("\n=== Starting Prefill Profiling ===")
    print(f"Note: Using max_tokens=1 to minimize decode overhead")

    # Start CUDA profiler for nsys
    try:
        torch.cuda.cudart().cudaProfilerStart()
        print("CUDA Profiler started (nsys will begin capturing)")
    except Exception as e:
        print(f"Note: CUDA profiler start failed (OK if not using nsys): {e}")

    # Run generation with NVTX markers
    # Use range_push/range_pop for compatibility with all PyTorch versions
    nvtx.range_push(f"prefill_{input_len}_tokens")
    try:
        torch.cuda.synchronize()
        tic = time.perf_counter()
        outputs = llm.generate(prompts, sampling_params)
        torch.cuda.synchronize()
        total_latency = time.perf_counter() - tic
    finally:
        nvtx.range_pop()

    # Stop CUDA profiler
    try:
        torch.cuda.cudart().cudaProfilerStop()
        print("CUDA Profiler stopped (nsys should dump traces)")
    except Exception as e:
        print(f"Note: CUDA profiler stop failed (OK if not using nsys): {e}")

    print("=== Profiling Complete ===\n")

    # Get memory after generation
    mem_after = get_gpu_memory_info()

    # Dump memory snapshot if enabled
    memory_snapshot_path = None
    if enable_memory_profile:
        memory_snapshot_path = os.path.join(
            output_dir, f"vllm_memory_prefill_{input_len}_nvfp4.pickle"
        )
        try:
            torch.cuda.memory._dump_snapshot(memory_snapshot_path)
            print(f"Memory snapshot saved to: {memory_snapshot_path}")
        except Exception as e:
            print(f"Failed to dump memory snapshot: {e}")
            memory_snapshot_path = None
        finally:
            torch.cuda.memory._record_memory_history(enabled=None)

    # Calculate metrics
    # Note: This includes minimal decode overhead (1 token), but prefill dominates
    throughput = (input_len * batch_size) / total_latency
    mem_delta = mem_after.get("allocated_gb", 0) - mem_before.get("allocated_gb", 0)
    peak_mem = mem_after.get("max_allocated_gb", 0)

    # Verify output
    for i, output in enumerate(outputs):
        generated_text = output.outputs[0].text
        print(f"Request {i}: Generated {len(output.outputs[0].token_ids)} token(s): {generated_text!r}")

    # Print results
    print("=" * 60)
    print("PREFILL PROFILING RESULTS (vLLM + NVFP4)")
    print("=" * 60)
    print(f"Model:               {model_path}")
    print(f"Input tokens:        {input_len}")
    print(f"Batch size:          {batch_size}")
    print(f"FP4 backend:         {backend_name}")
    print(f"Total latency:       {total_latency:.4f} s")
    print(f"Throughput:          {throughput:.2f} tokens/s")
    print(f"Peak memory:         {peak_mem:.2f} GB")
    print(f"Memory delta:        {mem_delta:.2f} GB")
    print("=" * 60)
    print("Note: Latency includes 1-token decode; prefill dominates with 4096 input tokens")

    # Save results to JSON
    results = {
        "timestamp": datetime.now().isoformat(),
        "engine": "vllm",
        "model_path": model_path,
        "quantization": "modelopt_fp4",
        "fp4_gemm_backend": backend_name,
        "input_len": input_len,
        "batch_size": batch_size,
        "total_latency_s": total_latency,
        "throughput_tokens_per_s": throughput,
        "memory": {
            "before_gb": mem_before.get("allocated_gb", 0),
            "after_gb": mem_after.get("allocated_gb", 0),
            "peak_gb": peak_mem,
            "delta_gb": mem_delta,
        },
        "memory_snapshot_path": memory_snapshot_path,
        "note": "includes 1-token decode; prefill dominates with large input",
    }

    results_path = os.path.join(
        output_dir, f"vllm_prefill_results_{input_len}_nvfp4.json"
    )
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to: {results_path}")

    # Cleanup
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Profile vLLM prefill stage with NVFP4 quantization"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="nvidia/Llama-3.1-8B-Instruct-NVFP4",
        help="Path to the NVFP4 quantized model",
    )
    parser.add_argument(
        "--input-len",
        type=int,
        default=4096,
        help="Number of input tokens (default: 4096)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size (default: 1)",
    )
    parser.add_argument(
        "--fp4-gemm-backend",
        type=str,
        default=None,
        choices=["flashinfer-cutlass", "flashinfer-cudnn", "flashinfer-trtllm"],
        help="FP4 GEMM backend (default: auto-select)",
    )
    parser.add_argument(
        "--enable-memory-profile",
        action="store_true",
        help="Enable detailed memory profiling with snapshot",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/vllm_profiles",
        help="Output directory for results (default: /tmp/vllm_profiles)",
    )
    parser.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="Tensor parallel size (default: 1)",
    )

    args = parser.parse_args()

    profile_prefill_only(
        model_path=args.model_path,
        input_len=args.input_len,
        batch_size=args.batch_size,
        fp4_gemm_backend=args.fp4_gemm_backend,
        enable_memory_profile=args.enable_memory_profile,
        output_dir=args.output_dir,
        tp_size=args.tp_size,
    )


if __name__ == "__main__":
    main()
