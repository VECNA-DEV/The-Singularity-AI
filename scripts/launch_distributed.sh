#!/bin/bash
# ==============================================================================
# The Singularity AI - 8x GPU Distributed Training Launch Script
# Uses NVIDIA NCCL for Data Parallelism & Context Parallelism (Ring Attention)
# ==============================================================================

set -e

NUM_GPUS=${1:-8}
CONFIG_FILE=${2:-"configs/7b_128k.json"}
DATA_PATH=${3:-"data/train.bin"}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-29500}

echo "=========================================================================="
echo " Starting Distributed Training Pipeline: Singularity-7B (128k Context)"
echo " Number of GPUs: ${NUM_GPUS}"
echo " Cluster Master: ${MASTER_ADDR}:${MASTER_PORT}"
echo " Model Config:   ${CONFIG_FILE}"
echo "=========================================================================="

export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=eth0
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Launch 1 process per GPU with rank identification
for ((RANK=0; RANK<NUM_GPUS; RANK++)); do
    echo "[Launcher] Spawning Rank ${RANK}/${NUM_GPUS} on GPU device cuda:${RANK}..."
    RANK=${RANK} WORLD_SIZE=${NUM_GPUS} LOCAL_RANK=${RANK} ./build/singularity train \
        --config 7b \
        --data ${DATA_PATH} \
        --steps 100000 \
        --batch_size 1 \
        --seq_len 131072 \
        --lr 3e-4 \
        > "logs/train_rank_${RANK}.log" 2>&1 &
done

echo "=========================================================================="
echo " All ${NUM_GPUS} GPU worker processes launched successfully in background."
echo " Monitor training progress: tail -f logs/train_rank_0.log"
echo "=========================================================================="

wait
