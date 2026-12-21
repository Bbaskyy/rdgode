# RDG: Reaction-Diffusion Graph Neural ODE

Our paper has been accepted for publication in **IEEE Transactions on Neural Networks and Learning Systems (TNNLS)**.

PyTorch implementation of **RDG**, a spatio-temporal forecasting model that combines temporal dilated convolutions, dynamic graph attention, and graph neural ODEs with diffusion and reaction terms.

## Overview

The model in `rdg.py` processes an input window of shape `(B, N, T, F)` (batch, nodes, time steps, features) and predicts `T_out` future steps for every node:

1. **Dynamic adjacency**: attention between nodes generates a graph adjacency `a_diff`, gated by a static semantic (DTW) graph.
2. **Pivotal subgraph**: the top-`k` pivotal nodes are selected per sample and combined with the attention graph to build `A_topk`.
3. **Reaction-Diffusion blocks**: each of the `blocks` blocks applies temporal convolutions, a diffusion ODE (`DiffODEG`) on `a_diff`, a reaction ODE (`ReacODEG`) on `A_topk`, batch normalization, and residual temporal decoding.
4. **Prediction head**: block outputs are pooled over the block dimension and mapped to the prediction horizon.

### Reaction mechanisms

| Name | Description |
| --- | --- |
| `AHUW` | adjacency (A) + feature (W) + temporal (U) interactions |
| `AHU` | adjacency (A) + temporal (U) interactions |
| `LHUW` | feature (W) + temporal (U) interactions with a negative adjacency term |
| `H(1-H)` | nonlinear self-reaction `x * (1 - x)` |
| `H(1-H^2)` | nonlinear self-reaction `x * (1 - x^2)` |
| `H(H-H^2)` | nonlinear self-reaction `x * (x - x^2)` |
| `H0` | linear self-reaction `x / 5` |

### Attention mechanisms

- `at`: temporal attention with a shared linear layer over concatenated node pairs.
- `w`: learned projections applied to each node's time series.

## Repository structure

```
.
├── args.py           # command-line arguments
├── run_stode.py      # training / evaluation entry point
├── rdg.py            # RDG model and temporal convolution blocks
├── odegcn.py         # diffusion / reaction ODE terms and ODE solver blocks
├── utils.py          # data loading, DTW graph construction, dataset splitting
├── eval.py           # masked MAE / RMSE / MAPE metrics
├── requirements.txt
└── data/
    ├── PEMS08/pems08.npz
    └── pems08_dtw_distance.npy
```

## Requirements

```bash
pip install -r requirements.txt
```

Python 3.8+ and PyTorch 1.13+ are recommended. The code runs on CPU if CUDA is not available.

## Data

The repository includes the PEMS08 dataset under `data/`. `read_pems_data` expects:

- `data/<dataset>/<dataset>.npz` containing a `data` array of shape `(T, N, F)`; only the first feature is used.
- `data/<dataset>_dtw_distance.npy` (optional): precomputed `(N, N)` DTW distance matrix. If it does not exist, it is computed on the first run, which can take a long time for large graphs.

Supported dataset names in `--filename` are `pems03`, `pems04`, `pems07`, `pems08`, and `pemsbay`. To use another PEMS dataset, place its `.npz` file at the matching path in `data/`.

## Usage

Train with the default configuration on PEMS08:

```bash
python run_stode.py
```

Common options:

```bash
python run_stode.py --filename pems08 --gpu 0 --epochs 200 --batch-size 64 \
    --his-length 12 --pred-length 12 --lr 1e-3 --log
```

| Argument | Default | Description |
| --- | --- | --- |
| `--gpu` | `0` | GPU index; CPU is used when CUDA is unavailable |
| `--epochs` | `200` | number of training epochs |
| `--batch-size` | `64` | batch size |
| `--filename` | `pems08` | dataset name |
| `--train-ratio` | `0.6` | ratio of training split |
| `--valid-ratio` | `0.2` | ratio of validation split |
| `--his-length` | `12` | input time steps |
| `--pred-length` | `12` | prediction time steps |
| `--sigma1` | `0.1` | sigma of the Gaussian kernel for the DTW graph |
| `--thres1` | `0.6` | threshold for the DTW graph |
| `--lr` | `1e-3` | learning rate (step decay every 50 epochs) |
| `--log` | off | write logs to file in addition to stdout |
| `--topk` | `0.15` | proportion of pivotal nodes |
| `--order` | `2` | order of the pivotal adjacency |
| `--reaction` | `AHUW` | reaction mechanism |
| `--blocks` | `6` | number of RDG blocks |
| `--attention` | `at` | adjacency attention mechanism |

## Outputs

Training creates `modelsave/<dataset>/` containing:

- `net_params_<dataset>_<reaction>_<topk>_<timestamp>.pkl`: state dict of the checkpoint with the best validation RMSE.
- `log_<dataset>_<reaction>_<topk>_<timestamp>.log`: training log when `--log` is enabled.

After training, the best checkpoint is reloaded and evaluated on the test split. Metrics (RMSE, MAE, MAPE) are reported on denormalized values with zeros masked.
