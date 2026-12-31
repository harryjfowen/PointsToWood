
# Reflectance-Modulated Anisotropic Convolutions for Leaf-Wood Segmentation Across Diverse Forest TLS Data

**PointsToWood** — wood-leaf semantic segmentation of TLS forest point clouds.

![Probability of wood predicted by our model from blue to red](images/our_tropical.png)
<sub>Probability of wood (blue = low, red = high). Data: Wang et al., 2021.</sub>

---

**[Project Page](https://harryjfowen.github.io/PointsToWood)** &nbsp;·&nbsp; **[GitHub](https://github.com/harryjfowen/PointsToWood)**

---

### Paper

> **PointsToWood: Reflectance-Modulated Anisotropic Convolutions for Leaf-Wood Segmentation Across Diverse Forest TLS Data**
> Owen, H. J. F., Allen, M. J. A., Grieve, S. W. D., Wilkes, P., Flynn, W. R. M., Lines, E. R. *(under review)*

For the implementation described in the preprint, see the `version1.0-paper` branch.

---

## Quick Start

```bash
cd pointstowood
python predict.py your_plot.ply
```

Output: `your_plot-ptw.ply` beside the input, with all input columns plus `prediction` (0 = leaf, 1 = wood) and `pwood` (0.0–1.0). The whole plot is processed in one pass; no files are written in between.

---

## Installation

**Requirements:** Linux, CUDA 12.9, NVIDIA driver 570+, conda/mamba

```bash
bash pointstowood/install.sh
conda activate ptw
```

The script creates a `ptw` conda environment with Python 3.11, PyTorch 2.8.0, and all PyG extensions.

---

## Model Weights (Git LFS)

```bash
# Install Git LFS if needed
sudo apt-get install git-lfs
git lfs install

# Pull weights after cloning
git lfs pull
```

| File | Description |
|---|---|
| `model/h4mcc-eu.pth` | EU teacher model (default, ~20M params) |
| `model/h4mcc-finland.pth` | Distilled — Finnish forest (~1M params) |
| `model/h4mcc-poland.pth` | Distilled — Polish forest (~1M params) |
| `model/h4mcc-spain.pth` | Distilled — Spanish forest (~1M params) |

---

## Inference

```bash
# Default (EU teacher)
python predict.py your_plot.ply

# Biome-specific model
python predict.py your_plot.ply --region finland

# Geometry only (no reflectance)
python predict.py your_plot.ply --no-refl

# Several plots at once
python predict.py plot1.ply plot2.ply
```

Key options:

```
--region eu|finland|poland|spain  biome model (default eu)
--model NAME_OR_PATH              checkpoint in model/, or a path to a checkpoint
--spacing 0.02                    cell size in metres (one brightest return per cell)
--rotations 2                     rotations about z to average (alias --tta)
--no-refl                         ignore reflectance
--is-wood 0.5                     wood threshold on pwood
--points-per-batch 0              points per network batch (0 = default)
--num-procs -1                    CPU threads (-1 = all)
```

Each plot is read in blocks and cut into 1 m cubes with a 16 cm margin, so a whole plot needs no tiling options. Cutting, batching and the network run as a pipeline, and the end of each run prints the time per step and the points per second. If a model file is a Git LFS placeholder, run `git lfs pull`.

LAS and LAZ input: reflectance comes from an extra dimension whose name contains `refl`, or else from `intensity` (an all-zero intensity counts as no reflectance). Other dimensions, such as `classification`, are kept in the output, which is always a PLY. If a plot has no reflectance, predict.py says that the result is based on shape alone.

---

## Training

### 1. Prepare data

Split raw `.ply` files into train/test/eval along the x-axis:

```bash
python split_ply.py /path/to/plots/ --prefix fin --output data/
```

Files are named by region prefix (`fin`, `spa`, `pol`, `gbr`, etc.) and written to `data/train/`, `data/test/`, `data/eval/`.

### 2. Train

```bash
# EU model (all European data)
python train.py --region eu --preprocess --device cuda

# Single biome
python train.py --region fin --preprocess --device cuda
```

---

## Knowledge Distillation

Distil a lightweight biome-specific student from the EU teacher:

```bash
python distill.py --region fin --preprocess --teacher-model h4mcc-eu.pth
```

---

## Architecture

A 3-stage encoder-decoder with a custom anisotropic convolution operator. LiDAR reflectance acts as a spatial modulator — weighting geometric neighbour contributions based on material properties rather than being treated as a flat input feature. The model falls back to geometry alone when reflectance is absent.

New models use fixed-radius neighbourhoods (KPConv-style): each stage takes up to 32 points within a radius of 2.5 cell sizes, with true distances and the number of points found, and `point_norm` normalises each point on its own, so predictions do not depend on which other cubes share a batch. Checkpoints store these settings; checkpoints without them run the original k-NN network unchanged. Two further settings exist but are off: `spread` (neighbours picked evenly over the radius) and `drop_prob` (random point dropping in training).

Four switchable parts sit on top of the radius mode. They are on by default in `train.py` and off for checkpoints without them. `steer` lets reflectance steer the gathering: three learned strengths (bright, even, dim) weight each neighbour, and a 23-value summary of brightness-weighted direction tensors replaces the old contrast tensors. `follow` uses those bright-direction tensors to weight the neighbour mixing, so mixing follows bright chains; it needs `steer`. `loops` runs the middle stage's block list several times with weights shared across loops, each loop with its own learned offset. `fine` gives the last decoder step a small per-point feature (offset from the focal point, reflectance and its difference), so points in one 3.2 cm cell can get different answers. Each part raises an error if used without radius mode.

Supervision uses a multi-scale contrastive boundary loss at every encoder stage and a cyclical focal loss schedule (0 → peak → 0 over training) to stabilise early gradients while focusing on hard boundary points mid-training. Decoder unpooling uses encoder cluster indices rather than k-NN interpolation.

Student models use the same architecture compressed by channel width and block depth, trained via knowledge distillation from the teacher.

---

## Evaluation Metric — H4-MCC

Models are selected and compared using **H4-MCC**: the harmonic mean of Matthews Correlation Coefficient (MCC) across four conditions:

| Condition | Description |
|---|---|
| Pure + reflectance | Unambiguous voxels, full sensor data |
| Edge + reflectance | Wood/leaf boundary voxels, full sensor data |
| Pure + geometry | Unambiguous voxels, XYZ only |
| Edge + geometry | Wood/leaf boundary voxels, XYZ only |

MCC is preferred over F1 because it accounts for both wood and leaf errors — F1 ignores true negatives and can appear high even when leaf classification is poor. The harmonic mean across all four conditions means a model must perform well in every setting: strong reflectance performance cannot mask failure on geometry-only inputs, and easy voxels cannot hide poor boundary classification.

---

## Region Prefixes

| `--region` | Data used |
|---|---|
| `eu` | All European prefixes |
| `global` | All files in pool |
| `fin` / `spa` / `pol` / ... | That prefix only |

---

## License

[Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](LICENSE)

Free for academic research, personal use, and non-commercial applications. Commercial use is prohibited without explicit permission from the authors.

---

## References

<sub>Mspace Lab (2024) ForestSemantic: A Dataset for Semantic Learning of Forest from Close-Range Sensing. Zenodo. https://doi.org/10.5281/zenodo.13285640.</sub>

<sub>Wang, Di; Takoudjou, Stéphane Momo; Casella, Eric (2021). LeWoS: A universal leaf-wood classification method to facilitate the 3D modelling of large tropical trees using terrestrial LiDAR. Dryad. https://doi.org/10.5061/dryad.np5hqbzp6.</sub>

<sub>Wan, Peng; Zhang, Wuming; Jin, Shuangna (2021). Plot-level wood-leaf separation for terrestrial laser scanning point clouds. Dryad. https://doi.org/10.5061/dryad.rfj6q5799.</sub>

<sub>Weiser, Hannah et al. (2024). Manually labeled terrestrial laser scanning point clouds of individual trees for leaf-wood separation. https://doi.org/10.11588/data/UUMEDI.</sub>

<sub>Owen, H. J. F., Lines, E., & Grieve, S. (2024). Plot-level semantically labelled terrestrial laser scanning point clouds (1.0). Zenodo. https://doi.org/10.5281/zenodo.13268500.</sub>

<sub>Van den Broeck, W.A.J., Terryn, L., Chen, S., Cherlet, W., Cooper, Z.T. and Calders, K. (2025). Pointwise deep learning for leaf-wood segmentation of tropical tree point clouds from terrestrial laser scanning. ISPRS Journal of Photogrammetry and Remote Sensing, 227, pp.366–382. https://doi.org/10.1016/j.isprsjprs.2025.06.023</sub>

<sub>Van den Broeck, W.A.J., Terryn, L. and Calders, K. Leaf-wood annotated tropical tree point clouds from terrestrial laser scanning. [Dataset]. Associated publication: Van den Broeck et al. (2025). https://doi.org/10.1016/j.isprsjprs.2025.06.023</sub>

<sub>Ali, M., Biswas, A., Iglseder, A., Kumar, V., Kumar, S., Gupta, S., Hollaus, M., Pfeifer, N. and Lohani, B. (2026). Terrestrial and Airborne Laser Scanning Dataset of Trees in the Shivalik Range, India with Field Measurements and Leaf–Wood Classifications. Scientific Data, 13, Article 420.</sub>
