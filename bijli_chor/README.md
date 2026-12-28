# Bijli Chor: the code

Finds electricity theft on one transformer from smart-meter readings with least squares, and shows which thefts no residual or score test can see. Household usage is real (PRECON, 41 homes in Pakistan); the theft, line losses, noise and segment meters are simulated.

The maths needs only Python 3.9+ and NumPy. The browser app also needs Streamlit, and the figures matplotlib (`pip install -r requirements.txt` installs all three). Run everything from this folder, with `../data/` next to it.

The same demo is on the web, with nothing to install: https://bijli-chor.vercel.app (its code is in `../bijli_chor_web/`).

```
streamlit run app.py         # the live demo in the browser: http://localhost:8501
python3 -m unittest          # 33 checks, about 7 seconds (without Streamlit, the 26 concept checks run)
python3 demo.py              # the same demo in the terminal, under 1 second
python3 demo.py --seed 7     # the same on another street
python3 experiments.py all   # every results table in the report, a few minutes
python3 figures.py           # the report's Figures 2 to 5, into figures/
python3 grid_act.py          # the IEEE 14-bus closing act alone
```

## Files

| File | What it does | Plan concepts |
|---|---|---|
| `linalg_core.py` | Householder QR, triangular solves, least squares, and the normal equations (own Cholesky) for comparison. No `np.linalg` anywhere. | 3, 4, 5 |
| `data.py` | Loads the half-hourly PRECON files from `../data/precon_half/`. | |
| `simulate.py` | Picks a street of real homes, applies a theft (slowed meter, AC bypass, steady kunda load, copied neighbour load, perfect-crime shift), adds line loss and 1% noise. | 1 |
| `diagnostics.py` | Design matrix, standard errors from R, the flag rule, residual and rank checks, and the SVD twin warning (inverse iteration on R, no library SVD). | 2, 6, 7, 8 |
| `blindspots.py` | The Frisch-Waugh-Lovell parts q_i, the predicted score rise, the angle, the residual change. | 10, 11, 12 |
| `defences.py` | Computed line loss, segment meters solved block by block, the steady-theft alarm. | 13, 14, 15 |
| `grid_act.py` | IEEE 14-bus DC state estimation, chi-squared alarm (own incomplete gamma, no SciPy), stealthy attack a = Hc. | 17 |
| `experiments.py` | Reruns every experiment in the report with this code and saves the tables to `results/` (plus `curve.npy` and `conditioning.npy` for the figures). | all |
| `figures.py` | Draws the report's Figures 2 to 5 from this code and `results/`, into `figures/`, with the fonts in `fonts/`. `figures/fig1_app.png` is a screenshot of the website. | |
| `scenarios.py` | One real street and the planted thefts behind the demo, shared by `demo.py`, `app.py` and the website. | |
| `explain.py` | Words the answer after Solve for `app.py` and the website: who was caught, and if nobody was, why not and what would catch the thief. | |
| `demo.py` | The three acts, the perfect crime and the grid slide, in the terminal. | |
| `app.py` | The same demo in the browser (Streamlit): six sections, each with its own controls, a Solve button, charts with error bars and hover tooltips, a table view, and a short note on the linear algebra. | all |
| `tests/` | `test_app.py` opens every section of the app headlessly and presses Solve. The rest are concept checks: the 3-house example, QᵀQ = I, QR = M, Mᵀr = 0, P² = P, perfect crime gives k = 1, a steady theft changes no score, a copied load moves only the neighbour's score, the Δk formula equals a refit, standard errors, SVD twins, block least squares, (I − K)H = 0, chi-squared quantiles. | |

## Checked against the verification runs

The random draws match `../verification/bijli_chor/common.py`, so the same seeds give the same streets.

- `experiments.py table`: identical, line for line, to `verification/bijli_chor/results/exp6_results_table.txt` (for example 592/600 caught with 0.92% wrongly flagged; 179/600 and 8.95% for AC theft).
- `experiments.py blindspots`: identical to experiment 1 (steady 8/600, copied 8/600 with the neighbour flagged 583/584; the Δk identity holds to 3 × 10⁻¹³; 96.7%).
- `experiments.py steady`, `framing`, `grid`: identical to experiments 2d, 8, 9 and the 14-bus prototype.
- `experiments.py segments`: identical, line for line, to experiment 2c (segment meters: AC theft 8.95% to 4.00% wrongful flags with 8 segments; copied neighbour on another segment 7/528).
- `experiments.py limits` (new): the SVD warning names a planted near-identical pair on 200/200 streets and never fires on the same streets without it; the perfect crime gives every score 1 to within 3 × 10⁻¹⁴.
- The condition numbers in `conditioning` come from our own SVD routine and match NumPy's at every step.
- `experiments.py conditioning`: the same pattern as experiments 4 and 7. Our own Cholesky gives 1,500% error at κ = 4.8 × 10⁸ where NumPy's solver gave 1,600%.

## The browser app

Sections: The idea · Act 1 naive thief · Act 2 smart thief · Act 3 protected meters · Perfect crime · Grid finale. The sidebar picks the street (any number gives another real 30-day window) and, for Act 3, the number of segment meters and how well line loss is known.

For rehearsal, open a section directly with `?act=0` to `?act=5`, and add `&solve=1` to show the answer at once, for example http://localhost:8501/?act=2&solve=1. In the presentation, leave it off and press Solve live.

Colours: blue for honest houses, orange for the thief, aqua for the copied neighbour (the first three slots of a colour-blind-safe palette); a red ▼ and the word "flagged" or "alarm" mark the rule's decisions, so colour never carries meaning alone.

