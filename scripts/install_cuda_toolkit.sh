#!/usr/bin/env bash
# Install CUDA 12.6 Toolkit (nvcc only — runtime already in Isaac Sim)
# Required for PX4 build and external package compilation
# Driver 590 fully supports CUDA 12.6

set -euo pipefail

INSTALLER="cuda_12.6.0_560.28.03_linux.run"
DOWNLOAD_URL="https://developer.download.nvidia.com/compute/cuda/12.6.0/local_installers/${INSTALLER}"

echo "[cuda] Downloading CUDA 12.6 Toolkit installer..."
wget -q --show-progress -O "/tmp/${INSTALLER}" "${DOWNLOAD_URL}"

echo "[cuda] Installing toolkit only (no driver override)..."
sudo sh "/tmp/${INSTALLER}" --toolkit --silent --override

echo "[cuda] Adding to PATH..."
echo 'export PATH=/usr/local/cuda-12.6/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc

source ~/.bashrc
nvcc --version
echo "[cuda] CUDA 12.6 Toolkit installed successfully."
