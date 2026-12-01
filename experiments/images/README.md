# Kodak image fitting

## Setup

```bash
pip install -r requirements.txt
bash scripts/download_kodak.sh        # Kodak images -> data/kodak/
```

## Run

```bash
bash scripts/kodak_relu_propolar.sh   # ReLU MLP + ProPolar
bash scripts/kodak_relu_adam.sh       # ReLU MLP + Adam
```

Results are written to `results/<script name>/kodimXX/`, and the mean over the images is printed at the end.
Use `IMAGES="01 05"` to run a subset and `CUDA_VISIBLE_DEVICES` to select the GPU.

## Attribution

Adapted from [stable_rank_inrs](https://github.com/jqmcginnis/stable_rank_inrs) (MIT License, see `LICENSE`).
