#!/usr/bin/env bash
# Creates the "ptw" conda environment: Python 3.11, PyTorch 2.8.0 (CUDA 12.9) and the other packages.
set -euo pipefail

ENV_NAME="ptw"
PYTHON_VERSION="3.11"

if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
    echo "Could not find conda.sh in ~/miniconda3/etc/profile.d/"
    exit 1
fi

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "Conda env '$ENV_NAME' already exists. Skipping creation."
else
    mamba create -n "$ENV_NAME" "python=${PYTHON_VERSION}" pip -c conda-forge -y
fi

conda activate "$ENV_NAME"

# PyTorch with CUDA 12.9
pip install --upgrade pip
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129

# torch_scatter matched to torch 2.8.0 + cu129
pip install torch_scatter -f https://data.pyg.org/whl/torch-2.8.0+cu129.html

# Neighbour search (warp), point clouds, numba for thinning, forest_pathlength.py
pip install "warp-lang>=1.20" numpy pandas numba tqdm laspy lazrs-python plyfile \
  networkx scikit-learn scipy scikit-fmm tensorboard

# Optional: experiment logging for train.py --wandb
# pip install wandb

# Sanity check
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
import torch_scatter, warp
print("warp:", warp.__version__)
PY
