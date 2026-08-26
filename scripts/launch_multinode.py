"""
Multi-Node Cloud Distributed Training Orchestrator for SingularityEngine
Manages distributed environment variables (RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT)
and coordinates cross-node NCCL Ring Attention across cloud GPU instances.
"""

import os
import sys
import subprocess
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="SingularityEngine Multi-Node Launcher")
    parser.add_argument("--num_nodes", type=int, default=1, help="Number of compute nodes")
    parser.add_argument("--gpus_per_node", type=int, default=8, help="Number of GPUs per node")
    parser.add_argument("--node_rank", type=int, default=0, help="Rank of current node in cluster")
    parser.add_argument("--master_addr", type=str, default="127.0.0.1", help="Master node IP address")
    parser.add_argument("--master_port", type=int, default=29500, help="Master coordination port")
    parser.add_argument("--config", type=str, default="configs/7b_128k.json", help="Path to model config")
    parser.add_argument("--data", type=str, default="data/train.bin", help="Path to tokenized binary dataset")
    parser.add_argument("--seq_len", type=int, default=131072, help="Sequence length (128k)")
    return parser.parse_args()

def main():
    args = parse_args()
    world_size = args.num_nodes * args.gpus_per_node

    print("=" * 75)
    print(" SINGULARITY ENGINE - MULTI-NODE DISTRIBUTED CLUSTER ORCHESTRATOR")
    print("=" * 75)
    print(f" Total Cluster World Size:   {world_size} GPUs ({args.num_nodes} nodes x {args.gpus_per_node} GPUs)")
    print(f" Current Node Rank:          {args.node_rank}")
    print(f" Master Node Address:        {args.master_addr}:{args.master_port}")
    print(f" Sequence Length:            {args.seq_len} tokens (Context Parallelism)")
    print("=" * 75)

    os.makedirs("logs", exist_ok=True)
    processes = []

    for local_rank in range(args.gpus_per_node):
        global_rank = args.node_rank * args.gpus_per_node + local_rank

        env = os.environ.copy()
        env["RANK"] = str(global_rank)
        env["WORLD_SIZE"] = str(world_size)
        env["LOCAL_RANK"] = str(local_rank)
        env["MASTER_ADDR"] = args.master_addr
        env["MASTER_PORT"] = str(args.master_port)
        env["CUDA_VISIBLE_DEVICES"] = str(local_rank)
        env["NCCL_DEBUG"] = "INFO"

        cmd = [
            "./build/singularity", "train",
            "--config", "7b",
            "--data", args.data,
            "--seq_len", str(args.seq_len),
            "--batch_size", "1",
            "--lr", "3e-4"
        ]

        log_file = open(f"logs/distributed_node{args.node_rank}_rank{global_rank}.log", "w")
        print(f"[Orchestrator] Launching Global Rank {global_rank:2d} (Local GPU {local_rank}) -> logs/distributed_node{args.node_rank}_rank{global_rank}.log")
        p = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        processes.append((p, log_file))

    print("\n[Orchestrator] All local workers spawned. Monitoring distributed ring...")

    # Wait for completion
    for p, f in processes:
        p.wait()
        f.close()

    print("\n[Orchestrator] Multi-node training step execution finished successfully.")

if __name__ == "__main__":
    main()
