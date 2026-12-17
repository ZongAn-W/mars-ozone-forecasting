# Shared Conditional Gating for Multi-Step Spatiotemporal Forecasting of Martian Ozone

This repository contains the model, data preparation, and evaluation code for the paper's primary multi-step Mars ozone forecasting experiment. It implements shared conditional gating (SCG): one bounded additive conditional gate with a single shared set of parameters is reused after spatial encoding, between the two temporal translator blocks, and before spatial decoding. The training and evaluation code follows the reported chronological 70/15/15 evaluation protocol.

## Model and experiment

- Input sequence: 20 time steps on a 36 × 72 grid, with channels `[O3, U, V, S, T]`
- Forecast horizon: 20 time steps
- Auxiliary inputs: solar longitude (`Ls`) and MOLA topography
- Model: `GateCompositionSimVP` implementing SCG with one shared conditional gate at `enc_out`, `block`, and `dec_in`; the gate uses static MOLA elevation and historical solar longitude (`Ls`) to produce bounded additive corrections
- Parameter count: 598,754 (529,153 backbone + 69,601 shared gate)
- Data split: chronological 70/15/15 split using `strict_timeline_windows_v1`
- Training configuration: at most 20 epochs, nominal effective batch size 16 (micro-batch 8 × gradient accumulation 2), learning rate 0.001, seeds 11/22/33, early-stopping patience 5

The model and training configuration is in [`src/main_model.json`](src/main_model.json). The training script records metrics, checkpoints, and run metadata under `outputs/`.

## Repository layout

```text
paper-repository/
├── README.md
├── CITATION.cff
├── LICENSE
├── requirements.txt
├── data/
├── src/
├── notebooks/
├── figures/
└── .gitignore
```

## Environment

Python 3.11 is recommended. Install PyTorch for your compute environment, then install the remaining dependencies:

```bash
python -m pip install torch==2.6.0
python -m pip install -r requirements.txt
```

For CUDA 12.4, install the matching PyTorch wheel from the official PyTorch index:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

## Data

The source data are not included. Obtain the OpenMARS, MCD, and MOLA data from their original providers and follow their terms of use. Place the files in this layout, or pass a different root with `--data-root`:

```text
data/
├── OpenMARS/                         # OpenMARS NetCDF files containing o3col and Ls
├── MCD/                              # MCD NetCDF files containing U_Wind, V_Wind,
│                                     # Solar_Flux_DN, and Temperature
└── topography/project_assets/
    └── mola_topography_5deg.nc       # 36 × 72 MOLA elevation grid, in meters
```

The loader reads `.nc` files from the `OpenMARS/` and `MCD/` directories. The topography file can also be supplied with `--topography`. For a different data location, use `--data-root PATH`.

## Run

From the repository root, inspect the available options with:

```bash
python src/train.py --help
```

Run the primary experiment after placing the data in `data/`:

```bash
python src/train.py --run-name paper-main
```

For a short pipeline check:

```bash
python src/train.py --dry-run --device cpu
```

Training requires the full input dataset. The dry run loads the data and executes a model forward pass, so it also requires the data files.

To evaluate a trained checkpoint on the test split, specify its seed and path:

```bash
python src/train.py --seed 11 --checkpoint outputs/paper-main/seed-11/best.pth
```

## Citation

Please cite the software using the metadata in [`CITATION.cff`](CITATION.cff). The paper's Data Availability statement links to this repository.

## License

The authors reserve all rights. See [`LICENSE`](LICENSE) for the terms that apply to this repository.
