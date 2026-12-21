# RDG: Reaction-Diffusion Graph Neural ODE

Our paper has been accepted for publication in **IEEE Transactions on Neural Networks and Learning Systems (TNNLS)**.

PyTorch implementation of **RDG**, a spatio-temporal forecasting model that combines temporal dilated convolutions, dynamic graph attention, and graph neural ODEs with diffusion and reaction terms.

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

