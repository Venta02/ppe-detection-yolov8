#!/bin/bash
# Helper script untuk run container dengan setting yang sudah dioptimasi
# untuk RAM 8GB + RTX 3050 6GB
#
# Usage: ./scripts/run_container.sh

# Pastikan kamu run dari folder PytorchGPU (parent dari Code/ppe-detection)
# Atau ganti $(pwd) dengan path absolute

CONTAINER_NAME="ppe-detection-container"

echo "🚀 Starting PPE detection container..."
echo "   shm-size : 2g"
echo "   memory   : 5g"
echo "   GPU      : enabled"
echo ""

docker run --gpus all -it \
    --name "$CONTAINER_NAME" \
    -p 8888:8888 \
    -p 8501:8501 \
    --shm-size=2g \
    --memory=5g \
    -v "$(pwd):/app" \
    --rm \
    my-pytorch-gpu-jupyter
