# Verification runs

Every number in the version 2 plan comes from a script in this folder. Results are saved next to the scripts.

## Bijli Chor (`bijli_chor/`)

Needs Python 3.9 or newer with NumPy. The figures also need matplotlib. Run from inside `bijli_chor/`:

| Script | What it checks | Output |
|---|---|---|
| `exp1_blind_spots.py` | The four theft shapes; the Frisch-Waugh-Lovell identity; catch rate against the predicted score rise | `results/exp1_blind_spots.txt`, `results/curve.npy` |
| `exp2_defences.py` | Fixed-loss alarm and segment meters when the regression estimates the loss | `results/exp2_defences.txt` |
| `exp2d_known_loss.py` | Steady-theft alarm when line loss is computed to within 10% or 25% | `results/exp2d_known_loss.txt` |
| `exp3_ninety_days.py` | Why 90 days gave more wrongful flags than 30 | `results/exp3_ninety_days.txt` |
| `exp4_conditioning.py` | Own Householder QR against the normal equations | `results/exp4_conditioning.txt` |
| `exp5_intercept.py` | Variance factor and condition number of the fixed-loss term | `results/exp5_intercept.txt` |
| `exp6_results_table.py` | The plan's main results table, both models, both rules, 7, 30 and 90 days | `results/exp6_results_table.txt` |
| `exp7_noisy_conditioning.py` | Experiment 4 again with the simulation's 1% noise: both methods lose a near-twin's own score; the pair's score stays accurate | `results/exp7_noisy_conditioning.txt` |
| `exp8_false_alarms_per_street.py` | Experiment 2d's false alarms counted per street instead of per segment | `results/exp8_false_alarms_per_street.txt` |
| `exp9_ac_framing.py` | Whether the honest homes flagged under AC theft were pushed up by the stolen AC load | `results/exp9_ac_framing.txt` |
| `make_figures.py` | Figures 1 to 3 for the plan (needs matplotlib, for example `uv run --with numpy --with matplotlib python make_figures.py`) | `results/figures/` |

`common.py` holds the street selection, theft shapes, losses and noise. These are identical to the earlier prototype, so the version 1 numbers reproduce exactly (592/600 caught, 0.92% wrongly flagged). The data is the 41 PRECON homes averaged to half-hours, in `../data/precon_half/`.

These scripts use NumPy's solvers and stay as an independent check. The project's own code, which uses only its own QR, is in `../bijli_chor/`; its `experiments.py` reproduces these results exactly.

## Earlier prototypes (`earlier_scripts/`)

Copies of the scripts behind the "Stronger linear algebra project ideas" report, moved out of a temporary folder:

- `blind.py`, `defend.py`, `real.py`: the first Bijli Chor checks (run with `python3 blind.py ../../data/precon_half`).
- `proto.py`: IEEE 14-bus stealthy attack and IEEE 118-bus N-1 screening (run with `python3 proto.py ../../data/grid/case14.m ../../data/grid/case118.m`).
- `gf_check.py`: Reed-Solomon over GF(256).
- `extract.py`: turns the PRECON archives into the half-hourly files.

## Other project ideas (`alternatives/`)

Feasibility checks for the alternatives in the report, with their own `results.md` files.
