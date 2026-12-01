# ProPolar: Progressive Polar Decomposition for Implicit Neural Representations

Official code for **ProPolar** (NeurIPS 2026).

## Installation

```bash
git clone https://github.com/pur3um/progressive_inrs.git
cd progressive_inrs
pip install -e .
```

## Quick start

```bash
python examples/minimal.py
```

## Image fitting (Kodak)

```bash
cd experiments/images
pip install -r requirements.txt
bash scripts/download_kodak.sh
bash scripts/kodak_relu_propolar.sh
```

See [`experiments/images`](experiments/images) for details.

## Acknowledgements

This code builds on [stable_rank_inrs](https://github.com/jqmcginnis/stable_rank_inrs) and
[Muon](https://github.com/KellerJordan/Muon).

## Citation

```bibtex
@inproceedings{kim2026propolar,
  title     = {ProPolar: Progressive Polar Decomposition for Implicit Neural Representations},
  author    = {Kim, Pureum and Ryu, Younggeon and Lee, Dongyoon and Lee, Hae Beom and Jin, Kyong Hwan},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
