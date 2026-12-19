# Group A - Siamese KPConv in modern PyTorch: does it still reproduce?

## What this folder contains
A plain-PyTorch reimplementation of Siamese KPConv (de Gélis, Lefèvre, Corpetti, ISPRS P&RS 2023). It needs no compiled extensions and uses Pointcept's batch conventions. It loads Iris de Gélis's original weights with `strict=True` and reproduces her published test score on Urb3DCD-V2.

The folder also holds:
- the training code for retraining from scratch;
- the inference script handed off to group E, which works on any pair of point clouds, labelled or not.

## Setup
Tested with Python 3.10, PyTorch 2.12 (CUDA 13.0) on an RTX 5070 laptop GPU (Windows 11), and on Colab (T4).
```
# 1. install PyTorch for your GPU first: https://pytorch.org (RTX 50-series: CUDA 12.8 or newer)
# 2. then, from the repository root:
pip install -e groupA                      # package "siamkpconv" + numpy scipy plyfile pyyaml omegaconf
# or, without cloning:
pip install "git+https://github.com/jayd0421/twin_kpconv.git#subdirectory=groupA"
```
On Windows with conda, if Python aborts with `OMP: Error #15` (two OpenMP runtimes), set `KMP_DUPLICATE_LIB_OK=TRUE` in that environment only: `conda env config vars set KMP_DUPLICATE_LIB_OK=TRUE`.

## Data
Urb3DCD-V2, low-density ALS (`1-Lidar05`), from the shared Drive. Iris's checkpoint is `SiameseKPConv.pt`, also on the shared Drive. Both are gitignored. Expected layout, from the repository root:
```
data/1-Lidar05/{Train,Val,Test}/<tile>/pointCloud0.ply   # date 1
data/1-Lidar05/{Train,Val,Test}/<tile>/pointCloud1.ply   # date 2, field label_ch
weights/SiameseKPConv.pt
```
Test tiles: LyonS, LyonS3, LyonS4. Validation: Lyon, Lyon1. Training: 10 LyonN tiles.

## Reproduce our main number
From the repository root:
```
python groupA/scripts/evaluate.py --checkpoint weights/SiameseKPConv.pt --test_dir data/1-Lidar05/Test --out results/iris_weights
python groupA/scripts/export_results.py --metrics results/iris_weights/metrics.json --run iris_weights --weights "Iris original checkpoint (best_miou_ch)"
```
Expected result: **80.68 % mIoU over the 6 change classes** (82.87 % over all 7 classes) at full resolution on the Urb3DCD-V2 1-Lidar05 test set, with Iris's original weights. The published value is 80.12 % (ISPRS P&RS 2023, Table 6). On the 1 m points the result is 80.45 %. Runtime is about 4 min on an RTX 5070 laptop GPU. Per-class IoUs are all within 1 point of Table 8; see `results/comparison_urb3dcd_v2.csv`.

An earlier run rounded the coordinates to float32 before subsampling; Urb3DCD's y is about 5.18e6 m, so that meant 0.5 m steps. It gave 80.73 % and is kept in `results/ours_urb3dcd_v2_test.csv` as `iris_weights_float32coords_superseded`. Coordinates are now read in float64 and shifted before the float32 cast. That change moved 0.2-0.4 % of the predicted labels.

## Retraining from scratch (3 seeds, reduced budget)
Same settings for every seed, only `--seed` changes. Each run is 35 epochs and took 2.5-2.7 h on the RTX 5070 laptop GPU:
```
python groupA/scripts/train.py --config groupA/configs/siamkpconv_urb3dcd_local.yaml --seed 0 --epochs 35 --time_limit_hours 5 --out runs/seed0
python groupA/scripts/evaluate.py --checkpoint runs/seed0/best_miou_ch.pt --test_dir data/1-Lidar05/Test --out results/seed0
python groupA/scripts/export_results.py --metrics results/seed0/metrics.json --run seed0 --weights "retrained from scratch, seed 0, ..."
```
Training reruns resume from `latest.pt`. The checkpoint kept is the one with the best validation mIoU_ch.

Test results, mIoU_ch at full resolution:

| Run | mIoU_ch | mIoU all | Best validation mIoU_ch (epoch) |
|---|---|---|---|
| seed 0 | 77.66 | 80.18 | 75.85 (28) |
| seed 1 | 78.10 | 80.58 | 76.52 (11) |
| seed 2 | 78.79 | 81.21 | 77.03 (31) |
| **mean ± std (n = 3)** | **78.18 ± 0.57** | **80.66 ± 0.52** | |
| Iris's original weights, same pipeline | 80.68 | 82.87 | |
| Published (ISPRS 2023, Table 6) | 80.12 | | |

On the 1 m points, the mean ± std is 77.87 ± 0.59. The std is the sample standard deviation.

The retrained models are 2.5 points below Iris's weights. The largest per-class gaps are mobile object (87.27 ± 1.42 against 92.47), vegetation growth and new building. Two things limit this comparison:
- the budget is reduced: 35 epochs, while Iris's recipe stops after 50 epochs without improvement;
- validation mIoU_ch is noisy from epoch to epoch (seed 1 ranged from 64.6 to 76.5 after epoch 10), so the choice of best checkpoint is partly luck.

Per-class values are in `results/ours_urb3dcd_v2_test.csv`.

## Encoder Fusion SiamKPConv (TGRS 2024)
`siamkpconv/encoder_fusion.py` ports the model from Iris's repository github.com/IdeGelis/torch-points3d-SiamKPConvVariants. It has two encoders with no shared weights. The date-2 encoder receives the nearest-point difference `[x2, x2 - x1[nn]]` after every layer.

The repository has two variants:

| Variant | Skip connections | Trainable parameters (4 classes) | `--model` |
|---|---|---|---|
| `SiamEncFusionSkipKPConv` | `[x2, diff]` | 39,841,152, the value in TGRS 2024 Table V | `encoder_fusion` |
| `SiamEncFusionKPConv` | `diff` only | 39,144,832 | `encoder_fusion_diff_skips` |

`load_model`, `evaluate.py` and `predict.py` recognise the architecture from the checkpoint's tensors, so the same commands work for every model. `tests/test_encoder_fusion.py <clone of SiamKPConvVariants>` checks both variants against a model built from Iris's own modules: strict load of 471 tensors, max output difference 5e-7.

**Reproduced with Iris's original weights** (`weights/SiamEncFusionSkipKPConv.pt`, recognised as the Skip variant, strict load):
```
python groupA/scripts/evaluate.py --checkpoint weights/SiamEncFusionSkipKPConv.pt --test_dir data/1-Lidar05/Test --out results/ef_iris_weights
```
**85.85 % mIoU_ch** at full resolution (87.51 % over all 7 classes), 85.77 % on the 1 m points; published 85.19 % (TGRS 2024). About 4 min on the RTX 5070. Per-class values are in `results/ours_urb3dcd_v2_test.csv`.

Training from scratch uses the same pipeline and runs at 0.62 s/step on the RTX 5070 (0.43 for Siamese KPConv); it was only smoke-tested, not run in full:
```
python groupA/scripts/train.py --config groupA/configs/siamkpconv_urb3dcd_local.yaml --model encoder_fusion --seed 0 --epochs 35 --time_limit_hours 5 --out runs/ef_seed0
```

## For group E: transfer to other datasets
Our hand-off loads Iris's original weights and predicts the 7 Urb3DCD classes on any pair of point clouds.

**Option 1: PLY files.** Use this when the data has no labels, or labels from another label set.
```
# every sub-folder of DATA with pointCloud0.ply (date 1) and pointCloud1.ply (date 2)
python groupA/scripts/predict.py --checkpoint weights/SiameseKPConv.pt --data_dir DATA --out OUT --label_field none --save_logprobs
# or one pair with any file names
python groupA/scripts/predict.py --checkpoint weights/SiameseKPConv.pt --t1 date1.ply --t2 date2.ply --out OUT --label_field none --save_logprobs
```
Output, for every point of the date-2 file in file order:
- `<name>.npy`: int64 label, one of 0 unchanged, 1 new building, 2 demolition, 3 new vegetation, 4 vegetation growth, 5 missing vegetation, 6 mobile object. This is the format agreed with D.
- `<name>_logprobs.npy`: float32 `[N, 7]` log-probabilities. To map to MultiChange3D's unchanged / removed / added, sum `exp(logprobs)` over the classes of each target label. The mapping itself is group E's.
- `predictions.json`: per-tile point counts, predicted class counts and run provenance. A `metrics.json` with the Urb3DCD 7-class scores replaces it when every date-2 file has a `label_ch` field.

**Option 2: your own loader** (data-lidar). The model takes the Pointcept dict directly:
```python
from siamkpconv import load_model
model = load_model("weights/SiameseKPConv.pt", "cuda")   # strict load of Iris's best_miou_ch weights
with torch.no_grad():
    logp = model(batch)   # coord/offset = date 2, coord_t1/offset_t1 = date 1 -> [N_date2, 7] log-probs
```
`feat` and `feat_t1` are ignored, so you can leave them out. `tests/test_group_e_loader.py` checks this path with your `TrainCylinders`, `TestCylinders` and `collate`.

**What the original weights expect.** Keep these settings to stay comparable with the Urb3DCD numbers:
- xyz only: colour, intensity and normals are not used, and the input feature is the constant 1.
- Points on a 1 m grid; `predict.py` subsamples, and your loader should too.
- Vertical cylinders of 50 m radius, with coordinates shifted by the common minimum of both dates. Nothing is centred or scaled.
- Coordinates in metres.

`predict.py` reads coordinates in float64 and subtracts a 100 m-aligned offset before the float32 model. That keeps georeferenced data (UTM, Lambert-93) at full precision. Dense photogrammetry is reduced to 1 m points first; every original point then takes the label of its nearest 1 m point.

## Files
| Path | Purpose |
|---|---|
| `siamkpconv/spatial_ops.py` | grid subsampling, radius search, nearest neighbour, per sample (plain PyTorch) |
| `siamkpconv/kpconv.py` | KPConv operator, SimpleBlock, ResnetBBlock, KPDualBlock (parameter names = torch-points3d) |
| `siamkpconv/siamese_kpconv.py` | the Siamese KPConv model (ISPRS 2023 Fig. 2) and its configuration |
| `siamkpconv/encoder_fusion.py` | Encoder Fusion SiamKPConv (TGRS 2024), both variants of Iris's repository |
| `siamkpconv/models.py` | model registry; recognises the architecture from a checkpoint's tensors |
| `siamkpconv/checkpoint.py` | `load_model`: Iris's torch-points3d checkpoints, ours, or a plain state_dict; either model |
| `siamkpconv/urb3dcd.py` | PLY reading, 1 m subsampling, test cylinders, voting, full resolution, metrics |
| `siamkpconv/urb3dcd_train.py` | class-balanced random training cylinders and augmentation |
| `siamkpconv/kernel_points.py` | kernel point dispositions for training from scratch |
| `scripts/evaluate.py` | test-set scores (labels required) and per-tile predictions |
| `scripts/predict.py` | inference on any pair of point clouds, labels optional (hand-off to E) |
| `scripts/train.py` | training from scratch, config file, budget as parameters, resumable |
| `scripts/export_results.py` | writes `results/*.csv` from `metrics.json` and the published numbers |
| `configs/` | training configs: Colab Drive paths, and local paths relative to the repository root |
| `results/published_iris.csv` | Iris's published scores, with paper and table (to verify against the PDFs) |
| `results/ours_urb3dcd_v2_test.csv`, `results/comparison_urb3dcd_v2.csv` | our runs, and ours vs paper per class |
| `tests/` | synthetic pipeline, training, prediction and group E loader tests; operator, layer and Encoder Fusion tests against Iris's code |
| `notebooks/` | the Colab notebooks this code comes from (inference with the original weights; training) |

Tests, from `groupA/`: `python tests/test_pipeline.py`, `python tests/test_predict.py`, `python tests/test_training.py`. Optional ones:
- `python tests/test_group_e_loader.py` needs `pip install git+https://github.com/modiius/data-lidar.git`.
- `python tests/test_against_iris.py <clone of torch-points3d-SiameseKPConv>`
- `python tests/test_encoder_fusion.py <clone of torch-points3d-SiamKPConvVariants>` (the parameter count check runs without it)

## Credits and licence
MIT. `tests/reference_kpconv_ops.py` is copied from IdeGelis/torch-points3d-SiameseKPConv and keeps its BSD notice; it is used in tests only. `tests/reference_layer_test.py` copies Iris's `blocks.py`, `kernels.py` and `convolution_ops.py` at test time from a local clone. The other files were written from the papers, using Iris's code as the specification; each file's docstring names the original file it corresponds to.

References:
- I. de Gélis, S. Lefèvre, T. Corpetti, "Siamese KPConv: 3D multiple change detection from raw point clouds using deep learning", ISPRS J. Photogramm. Remote Sens. 197, 274-291, 2023.
- I. de Gélis, T. Corpetti, S. Lefèvre, "Change detection needs change information: improving deep 3D point cloud change detection", IEEE TGRS, 2024.
- H. Thomas et al., "KPConv: Flexible and deformable convolution for point clouds", ICCV 2019.
- Urb3DCD dataset (CC BY 4.0).
