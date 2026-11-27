# Neural-network interface normals for VOF-PLIC

Prediction of the interface normal `(normalx, normaly)` in a mixed cell from its 3×3
volume-fraction (VOF) patch, using small neural networks, and comparison against the
ELVIRA reconstruction inside a VOF advection solver.

## Pipeline

| Step | Script | Output |
|------|--------|--------|
| 1. Generate training / validation data (ellipse interfaces on a grid, 3×3 patches + exact normal and curvature) | `FillCsv.py` (uses `invert_vof.py` to append the phase-inverted copies) | `data.csv`, `validation.csv` |
| 2a. Train and validate the fully-connected patch network (500 epochs, one checkpoint per epoch) | `AItest.py` | `out/checkpoint_epoch_NN.pth`, `results/validation_report.png` |
| 2b. Train and validate the convolutional patch network (same data, same outputs) | `AItestCNN.py` | `out/checkpoint_epoch_NN.pth`, `validation_report.png` |
| 3. Error vs. epoch on a held-out test set (`sin.csv`) | `plotepochs.py` | `results/epoch_error_trends.png` |
| 4. Train/test loss history from the checkpoints | `Loss.py` | plot window |
| 5. CNN vs MLP: loss, angular error, direction confusion matrices | `compMLPCNN.py` | `results/model_comparison_report.png` |
| 6. True vs predicted angle, train / validation / test | `hexbin_correlation_report.py` | `results/hexbin_correlation_report.png` |
| 7. ELVIRA vs ML normals in a PLIC advection solver (Zalesak disk, single vortex) | `vof_elvira_ml.py` | VTK fields, `massa.csv`, convergence tables |

Scripts read and write relative to the working directory, so run them from the project root
(the figures in `results/` were produced there and copied in).

## Data

`data.csv` (~220 MB) and `validation.csv` (~60 MB) are not tracked in git. Regenerate them
with `FillCsv.py`, or download them from: https://1drv.ms/u/c/37c52aecc26b5a98/IQAPVNs64FdTRZTfmW5Ox_d-AUGmI4jE98u0ISiBdyo1coc?e=UOCfGX. `sin.csv` (test set) is included.
Columns: `v00 … v22` (3×3 volume fractions), `normalx`, `normaly`, `kappa`.

## Checkpoints

`out/` contains epoch 80 (the checkpoint used by `hexbin_correlation_report.py` and
`vof_elvira_ml.py`) and epoch 500 (final).

## Setup

```bash
pip install -r requirements.txt
python AItest.py            # train + validation report
python vof_elvira_ml.py --caso zalesak --N 128 --comparar
```
