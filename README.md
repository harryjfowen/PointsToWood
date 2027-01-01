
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
python predict.py your_plot.ply
```

Output: `your_plot-ptw.ply` beside the input, with all input columns plus `prediction` (0 = leaf, 1 = wood) and `pwood` (0.0–1.0). The whole plot is processed in one pass.

> **Status:** version 3.0 is in development. It has not been trained or run on a GPU yet, so no weights are included: train a model first (see [Training](#training)). Trained version 2.0 models do not load here; use them on the `version2.0` branch.

### What is new in 3.0

- **One plot in, one plot out.** No voxel folders and no preprocessing, for prediction or training.
- **Reflectance steers the network.** It decides which neighbours count, and separate directions are kept for bright and dim points.
- **Features follow lines.** They are passed along the local bright and dim lines, on the way down and on the way back up.
- **Exact neighbours within a fixed radius**, with an NVIDIA Warp hash grid.
- **A new loss:** cross entropy, wood overlap (Lovász) in each cube, and a contrast between wood and the leaf next to it.
- **Training can be stopped and resumed.**

---

## Installation

**Requirements:** Linux, [Miniconda](https://docs.conda.io/en/latest/miniconda.html) in `~/miniconda3` with `mamba`, and an NVIDIA driver that supports CUDA 12.9 for training on a GPU. Prediction also runs on a CPU, slowly.

```bash
bash install.sh
conda activate ptw
```

The script creates a `ptw` conda environment with Python 3.11, PyTorch 2.8.0, NVIDIA Warp and the packages in `install.sh`. `wandb` is optional (for `train.py --wandb`).

---

## Prediction

```bash
python predict.py plot.ply                         # model/ptw3.pth, results beside the input
python predict.py plot1.ply plot2.ply --out results
```

| Option | Default | Meaning |
|---|---|---|
| `--model` | `model/ptw3.pth` | checkpoint |
| `--out` | beside each input | folder for the results |
| `--points` | 32768 | points per network batch (raise it on a large GPU) |
| `--no-reflectance` | off | ignore reflectance |
| `--threshold` | 0.5 | wood threshold on `pwood` |

Input: `.ply`, `.las`, `.laz` or `.pcd`. Each plot is read in blocks and thinned to its brightest return per 2 cm cell. LAS and LAZ files are read too: reflectance comes from an extra dimension whose name contains `refl`, else from `intensity` (an all-zero intensity counts as no reflectance). The output is always a PLY. If a plot has no reflectance, predict.py says that the result is based on shape alone. The run prints the time of each step and the points per second.

---

## Training

Labelled plots go into three folders, one sub-folder per site (`data/train/<site>/<plot>.ply`). No preprocessing step is needed.

| Folder | What it is for |
|---|---|
| `data/train` | learned from; every site is drawn equally often, whatever its size |
| `data/val` | scored every epoch to pick the best one; a strip of every forest |
| `data/eval` | the test, never learned from and never used to choose: another strip of every forest, and a few whole plots that are new to the network |

To sort a plot library with a `metadata.csv` into these folders (whole plots are linked, cut ones are written as new files):

```bash
python split_library.py path/to/library
```

Every block of forest is cut into three: 10 % at one end for val, 15 % at the other for eval, the rest for train. The cut is turned so that both strips hold about as much wood as the whole plot. Four plots go to eval whole; only they show how the network does in a forest it has never seen. The choices are at the top of `split_library.py`. Once the recipe is settled, `--final` puts the eval plots into train as well, for the model to release.

Synthetic trees (site `boreal3d`) have no reflectance. In training they get a made-up one: two overlapping bell curves for wood and leaf, drawn anew for every cube, in the range measured on eleven real plots.

Then train:

```bash
python train.py --name ptw3
python train.py --name ptw3 --resume            # carry on after a stop (repeat any options you changed)
```

| Option | Default | Meaning |
|---|---|---|
| `--name` | `ptw3` | name of the run |
| `--epochs` | 100 | epochs |
| `--cubes` | 4000 | cubes drawn per epoch |
| `--points` | fits the GPU | points per batch; a single cube never holds more than 32768 |
| `--accumulate` | fits `--points` | batches per optimiser step (about 262,000 points per step in all) |
| `--no-compile` | off | do not use `torch.compile` |
| `--lr` | 1e-3 | highest learning rate |
| `--resume` | off | carry on from the last epoch |
| `--wandb` | off | log to Weights & Biases |

Each epoch up to 60 fixed cubes of every validation plot are scored (wood IoU, precision and recall, with and without reflectance). The best model by mean wood IoU (every site counts the same) is saved to `model/<name>.pth`; `model/<name>-last.pth` holds the state to resume from. Every 10 epochs the val and eval plots are written out as classified point clouds to `results/<name>/val` and `results/<name>/eval`, for looking at. One CSV line per epoch goes to `results/<name>/history.csv`. Each epoch draws new cubes, cut at new positions, from all training plots. Places where the network almost has the right answer (probability near 0.4) are drawn more often; places it gets confidently wrong are not, because their labels are often wrong, and places that stop improving lose their extra share. The first and last tenth of the epochs draw evenly.

The batch size is set to fill about two thirds of the GPU memory. 32,768 points need about 5 GB. Loss, wood IoU, F1 and balanced accuracy go to TensorBoard (`tensorboard --logdir results`). Time your own card first; the script also shows whether `torch.compile` would help:

```bash
python tests/speed.py data/train/some_site/some_plot.ply
```

If the GPU runs out of memory, lower `--points`; below 32768 the cubes are cut smaller too.

`scripts/gcp_train.sh` trains on a Google Cloud GPU: it makes the machine, trains, copies the results to a bucket and deletes the machine once they are saved. Run it without arguments to see its steps.

---

## How It Works

1. Thinning: the brightest return in each 2 cm cell is kept.
2. Cutting: the plot is cut into 2 m cubes, halved where they hold more than 32,768 points, with a 16 cm margin. The margin gives context; every point is answered exactly once.
3. Scales: the network works on cells of 3.2, 5.2 and 8.5 cm (0.02 m times 1.618 per level). Neighbours are all points within 2.5 cells, found exactly with a hash grid (NVIDIA Warp); features are gathered from the nearest 32.
4. Reflectance: values are turned into a rank within the plot (-1 to 1). The rank steers which neighbours are gathered and the directions they are weighted by.
5. Following: features are passed on between neighbouring cells along the local bright line (half the channels) and the local dim line (the other half), so the network does not rely on wood being the brighter class. The decoder does the same once at 5.2 and 3.2 cm, so the wider view travels along a twig instead of filling a box.
6. Loops and fine step: the blocks of the 5.2 cm stage run four times with shared weights and a learned offset per loop; a last step at 2 cm gives each point its own answer.
7. Decoder and norms: features are copied back cell by cell; every norm acts on one point alone, so a cube's answer never depends on the other cubes in the batch.
8. Loss: binary cross entropy on core points, a Lovász overlap term for the wood in each cube (so that a trunk does not drown the twigs of another cube in the batch), and a contrastive boundary term (weight 0.1) at the 2 cm point, 3.2 cm and 5.2 cm levels.

---

## License

[Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](LICENSE)

Free for academic research, personal use, and non-commercial applications. Commercial use is prohibited without explicit permission from the authors.

---

## References

<sub>Berman, M., Triki, A. R. and Blaschko, M. B. (2018). The Lovász-Softmax Loss: A Tractable Surrogate for the Optimization of the Intersection-Over-Union Measure in Neural Networks. CVPR. https://doi.org/10.1109/CVPR.2018.00464</sub>

<sub>Tang, L. et al. (2022). Contrastive Boundary Learning for Point Cloud Segmentation. CVPR. https://doi.org/10.1109/CVPR52688.2022.00830</sub>

<sub>Mspace Lab (2024) ForestSemantic: A Dataset for Semantic Learning of Forest from Close-Range Sensing. Zenodo. https://doi.org/10.5281/zenodo.13285640.</sub>

<sub>Wang, Di; Takoudjou, Stéphane Momo; Casella, Eric (2021). LeWoS: A universal leaf-wood classification method to facilitate the 3D modelling of large tropical trees using terrestrial LiDAR. Dryad. https://doi.org/10.5061/dryad.np5hqbzp6.</sub>

<sub>Wan, Peng; Zhang, Wuming; Jin, Shuangna (2021). Plot-level wood-leaf separation for terrestrial laser scanning point clouds. Dryad. https://doi.org/10.5061/dryad.rfj6q5799.</sub>

<sub>Weiser, Hannah et al. (2024). Manually labeled terrestrial laser scanning point clouds of individual trees for leaf-wood separation. https://doi.org/10.11588/data/UUMEDI.</sub>

<sub>Owen, H. J. F., Lines, E., & Grieve, S. (2024). Plot-level semantically labelled terrestrial laser scanning point clouds (1.0). Zenodo. https://doi.org/10.5281/zenodo.13268500.</sub>

<sub>Van den Broeck, W.A.J., Terryn, L., Chen, S., Cherlet, W., Cooper, Z.T. and Calders, K. (2025). Pointwise deep learning for leaf-wood segmentation of tropical tree point clouds from terrestrial laser scanning. ISPRS Journal of Photogrammetry and Remote Sensing, 227, pp.366–382. https://doi.org/10.1016/j.isprsjprs.2025.06.023</sub>

<sub>Van den Broeck, W.A.J., Terryn, L. and Calders, K. Leaf-wood annotated tropical tree point clouds from terrestrial laser scanning. [Dataset]. Associated publication: Van den Broeck et al. (2025). https://doi.org/10.1016/j.isprsjprs.2025.06.023</sub>

<sub>Ali, M., Biswas, A., Iglseder, A., Kumar, V., Kumar, S., Gupta, S., Hollaus, M., Pfeifer, N. and Lohani, B. (2026). Terrestrial and Airborne Laser Scanning Dataset of Trees in the Shivalik Range, India with Field Measurements and Leaf–Wood Classifications. Scientific Data, 13, Article 420.</sub>
