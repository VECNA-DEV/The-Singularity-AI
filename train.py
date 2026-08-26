#!/usr/bin/env python3
"""
The Singularity AI (Singularity-7B) - C++/CUDA Engine Training Orchestrator
Pure Bare-Metal C++/CUDA Training Controller with Automated Dataset Ingestion.
Seamlessly downloads, filters, and tokenizes Hugging Face / Open-Source datasets before launching C++/CUDA engine.
"""

import os
import sys
import json
import argparse
import subprocess
import shutil

BANNER = r"""
  ____  _                   _            _ _            _    ___ 
 / ___|(_)_ __   __ _ _   _| | __ _ _ __(_) |_ _   _   / \  |_ _|
 \___ \| | '_ \ / _` | | | | |/ _` | '__| | __| | | | / _ \  | | 
  ___) | | | | | (_| | |_| | | (_| | |  | | |_| |_| |/ ___ \ | | 
 |____/|_|_| |_|\__, |\__,_|_|\__,_|_|  |_|\__|\__, /_/   \_\___|
                |___/                          |___/             
   Bespoke C++/CUDA 7B Engine | 128k Long-Context FlashAttention
   [Framework-Free Bare-Metal Architecture | Native CUDA Core]
==================================================================
"""

def parse_args():
    parser = argparse.ArgumentParser(description="SingularityEngine C++/CUDA Training Controller")
    parser.add_argument("--config", type=str, default="configs/7b_128k.json", help="Path to model config JSON")
    parser.add_argument("--data", type=str, default="data/train.bin", help="Path to tokenized binary dataset")
    parser.add_argument("--dataset", type=str, default="", help="Download preset dataset (shakespeare, wikitext, tinystories)")
    parser.add_argument("--hf_dataset", type=str, default="", help="Download directly from Hugging Face (e.g. 'HuggingFaceFW/fineweb-edu')")
    parser.add_argument("--kaggle_dataset", type=str, default="", help="Download directly from Kaggle (e.g. 'username/dataset-name')")
    parser.add_argument("--steps", type=int, default=1000, help="Number of training iterations")
    parser.add_argument("--batch_size", type=int, default=1, help="Micro-batch size per GPU")
    parser.add_argument("--seq_len", type=int, default=131072, help="Context sequence length (128k context)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument("--distributed", action="store_true", help="Enable multi-GPU distributed training via NCCL")
    parser.add_argument("--num_gpus", type=int, default=8, help="Number of GPUs for distributed training")
    parser.add_argument("--build", action="store_true", help="Force recompilation of C++/CUDA engine via CMake")
    parser.add_argument("--benchmark", action="store_true", help="Run 128k FlashAttention TFLOPS & memory benchmark")
    parser.add_argument("--audit", action="store_true", help="Run deep analytical gradient and mathematical audit")
    parser.add_argument("--generate", action="store_true", help="Run text generation inference from model weights")
    parser.add_argument("--prompt", type=str, default="Artificial intelligence at the singularity", help="Inference prompt")
    parser.add_argument("--weights", type=str, default="", help="Path to model checkpoint binary (.bin)")
    return parser.parse_args()


def find_binary():
    """Locates the compiled C++/CUDA engine executable."""
    candidates = [
        "./build/singularity",
        "./build/Release/singularity.exe",
        "./build/singularity.exe",
        "./bin/singularity",
        "./singularity",
        "./singularity.exe"
    ]
    for c in candidates:
        if os.path.exists(c) and os.access(c, os.X_OK if os.name != "nt" else os.R_OK):
            return os.path.abspath(c)
    return None


def build_engine():
    """Compiles the bespoke C++/CUDA engine using CMake."""
    print("[Engine Builder] Initializing CMake build environment for C++/CUDA engine...")
    os.makedirs("build", exist_ok=True)

    cmake_path = shutil.which("cmake")
    if not cmake_path:
        print("[Error] CMake not found on PATH. Please install CMake 3.20+ to compile the engine.")
        sys.exit(1)

    print("[Engine Builder] Running CMake configuration (C++20, CUDA 12+, cuBLAS, NCCL)...")
    res = subprocess.run(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"])
    if res.returncode != 0:
        print("[Error] CMake configuration failed.")
        return False

    print("[Engine Builder] Compiling custom CUDA kernels, memory pool, and 7B autograd graph...")
    res = subprocess.run(["cmake", "--build", "build", "--config", "Release", "--parallel"])
    if res.returncode != 0:
        print("[Error] Engine compilation failed.")
        return False

    print("[Engine Builder] Native C++/CUDA engine built successfully.\n")
    return True


def ensure_dataset(args):
    """
    Checks if binary dataset exists. If missing or if user requested a dataset download,
    automatically invokes scripts/prepare_dataset.py to fetch, filter, and tokenize.
    """
    data_path = args.data
    needs_prep = not os.path.exists(data_path) or os.path.getsize(data_path) == 0 or bool(args.hf_dataset or args.kaggle_dataset or args.dataset)

    if needs_prep:
        print("[DataLoader] Dataset missing or download requested. Invoking Dataset Preparation Pipeline...")
        prep_cmd = [sys.executable, "scripts/prepare_dataset.py", "--output_dir", os.path.dirname(data_path) if os.path.dirname(data_path) else "data"]
        
        if args.hf_dataset:
            prep_cmd += ["--hf_dataset", args.hf_dataset]
        elif args.kaggle_dataset:
            prep_cmd += ["--kaggle_dataset", args.kaggle_dataset]
        elif args.dataset:
            prep_cmd += ["--dataset", args.dataset]
        else:
            prep_cmd += ["--dataset", "shakespeare"]
            
        res = subprocess.run(prep_cmd)
        if res.returncode != 0:
            print("[Error] Dataset preparation failed.")
            sys.exit(1)


def launch_single_gpu(binary, args, config_type):
    """Launches the native C++/CUDA training binary on a single GPU."""
    cmd = [
        binary, "train",
        "--config", config_type,
        "--data", os.path.abspath(args.data),
        "--steps", str(args.steps),
        "--batch_size", str(args.batch_size),
        "--seq_len", str(args.seq_len),
        "--lr", str(args.lr)
    ]
    print(f"[Launcher] Executing Native C++/CUDA Engine:\n  {' '.join(cmd)}\n")
    subprocess.run(cmd)


def launch_distributed_gpu(args):
    """Launches multi-GPU distributed training pipeline via NCCL orchestrator."""
    print(f"[Distributed] Initializing {args.num_gpus}x GPU Distributed Context Parallel Pipeline...")
    cmd = [
        sys.executable, "scripts/launch_multinode.py",
        "--gpus_per_node", str(args.num_gpus),
        "--config", args.config,
        "--data", args.data,
        "--seq_len", str(args.seq_len)
    ]
    subprocess.run(cmd)


def main():
    print(BANNER)
    args = parse_args()

    # 1. Mathematical Audit
    if args.audit:
        print("[Audit] Running Mathematical Invariant & Gradient Derivative Verification...")
        subprocess.run([sys.executable, "tests/deep_math_audit.py"])
        return

    # 2. Benchmark
    if args.benchmark:
        binary = find_binary()
        if not binary:
            if not build_engine(): return
            binary = find_binary()
        if binary:
            subprocess.run([binary, "benchmark", "--seq_len", str(args.seq_len)])
        return

    # 3. Inference Generation
    if args.generate:
        binary = find_binary()
        if not binary:
            if not build_engine(): return
            binary = find_binary()
        if binary:
            cmd = [binary, "generate", "--prompt", args.prompt]
            if args.weights: cmd += ["--weights", args.weights]
            subprocess.run(cmd)
        return

    # 4. Training Pipeline Execution
    print(f"[Configuration] Loading {args.config}...")
    if os.path.exists(args.config):
        with open(args.config, "r") as f:
            cfg = json.load(f)
        print(f"  Model Type:        {cfg.get('model_type', 'singularity-7b')}")
        print(f"  Parameters:        7.24 Billion (32 Layers, 4096 Hidden Dim, GQA 4:1)")
        print(f"  Context Window:    {args.seq_len:,} tokens ({args.seq_len // 1024}k Context)")
        print(f"  Framework:         Custom Bare-Metal C++/CUDA Engine (No PyTorch)")
        print("=" * 66)

    # Automatically prepare dataset if missing or requested
    ensure_dataset(args)

    # Check / Build native binary
    binary = find_binary()
    if args.build or not binary:
        print("[Engine] Native C++/CUDA binary not found. Initiating build...")
        if not build_engine():
            print("[Error] Build step could not complete.")
            return
        binary = find_binary()

    config_type = "7b" if "7b" in args.config else "micro"

    if binary:
        if args.distributed:
            launch_distributed_gpu(args)
        else:
            launch_single_gpu(binary, args, config_type)
    else:
        print("[Notice] Native C++/CUDA engine source code is ready in 'src/'.")
        print("[Notice] On GPU clusters, compile with: cmake -B build && cmake --build build --config Release")


if __name__ == "__main__":
    main()
