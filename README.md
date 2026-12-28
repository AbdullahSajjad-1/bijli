# Bijli Chor

Finding electricity theft with least squares, and proving which thefts no meter check can see.
A Linear Algebra course project.

Live demo, nothing to install: https://bijli-chor.vercel.app

A transformer meter measures what a whole street draws; each house meter reports its own share.
Every half-hour gives one linear equation, so a month gives 1,440 equations in 41 unknowns (one
honesty score per house plus fixed loss). We solve them by least squares with our own Householder QR,
flag houses whose score is too high, and prove with the Frisch–Waugh–Lovell theorem which thefts
(a steady kunda load, a load copied from a neighbour, the "perfect crime") no score test can ever see.
The same theorem explains stealthy attacks on a power grid's state estimator (IEEE 14-bus).

## Quick start

```
cd bijli_chor
pip install -r requirements.txt      # numpy, streamlit, matplotlib
python -m unittest                   # 33 tests
python demo.py                       # the demo in the terminal
streamlit run app.py                 # the demo in the browser: http://localhost:8501
python experiments.py all            # every results table, saved to bijli_chor/results/
python figures.py                    # the report's Figures 2 to 5, into bijli_chor/figures/
```

## Layout

| Folder | What it holds |
|---|---|
| `bijli_chor/` | The system: own linear algebra (no `np.linalg`), simulation, detector, defences, grid act, app, experiments, tests. See [bijli_chor/README.md](bijli_chor/README.md). |
| `bijli_chor_web/` | The same demo as a website: a page and one Python function that runs the code in `bijli_chor/`. See [bijli_chor_web/README.md](bijli_chor_web/README.md). |
| `data/precon_half/` | Half-hourly usage of 41 homes in Pakistan, averaged from the per-minute PRECON data. |
| `data/grid/case14.m` | IEEE 14-bus test case from MATPOWER. |
| `verification/` | Independent check scripts that rerun the experiments with NumPy's own solvers. |

## Data

- PRECON: A. Nadeem and N. Arshad, "PRECON: Pakistan Residential Electricity Consumption Dataset," ACM e-Energy 2019, doi:10.1145/3307772.3328317.
- IEEE 14-bus case: R. D. Zimmerman, C. E. Murillo-Sánchez and R. J. Thomas, "MATPOWER," IEEE Transactions on Power Systems 26(1), 2011.

Theft, line losses, noise and segment meters are simulated, so the true thieves are always known.
