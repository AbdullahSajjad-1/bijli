"""Load the real household data: PRECON (LUMS), 41 homes in Pakistan, June 2018 to May 2019.

The raw per-minute CSVs were averaged to half-hours by verification/earlier_scripts/extract.py
(a half-hour counts only if at least 15 of its 30 minutes were recorded; otherwise it is NaN).
Each file data/precon_half/HouseN.csv.f64 holds 2 x 17,568 float64 values: total use, then AC use,
in kW, one value per half-hour starting 1 June 2018 00:00.
"""
import glob
import os
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.join(HERE, '..', 'data', 'precon_half')
START = datetime(2018, 6, 1)
SLOTS_PER_DAY = 48


class Homes:
    """usage, ac: (half-hours x homes) arrays in kW, NaN where a half-hour was not recorded.
    names: the file name of each home, in column order."""

    def __init__(self, usage, ac, names):
        self.usage, self.ac, self.names = usage, ac, names

    @property
    def n_slots(self):
        return self.usage.shape[0]

    @property
    def n_homes(self):
        return self.usage.shape[1]

    def time_of(self, slot):
        """Calendar time of a half-hour index."""
        return START + timedelta(minutes=30 * int(slot))


@lru_cache(maxsize=2)
def load_homes(folder=DEFAULT_DIR):
    """Read every HouseN.csv.f64 in sorted file-name order (the order the experiments rely on)."""
    files = sorted(glob.glob(os.path.join(folder, '*.f64')))
    if not files:
        raise FileNotFoundError(f'no .f64 files in {os.path.abspath(folder)}; see data.py for how they are made')
    D = np.array([np.fromfile(f).reshape(2, -1) for f in files])
    names = [os.path.basename(f).replace('.csv.f64', '') for f in files]
    return Homes(D[:, 0].T, D[:, 1].T, names)
