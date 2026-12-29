# Virtual station uncertainty: Monte Carlo and Bayesian

Uncertainty of SWOT-based Manning discharge at the Devghat virtual station. A Monte Carlo run propagates errors in WSE, slope, cross-section and n; a Bayesian run (MCMC with `emcee`) calibrates n by season, a slope multiplier, a datum offset and a bed shift against the measured discharge dates.

Part of the M.S. thesis on a SWOT-based virtual river gauging station on the Narayani (Gandaki) River at Devghat, Nepal.

## Scripts

| Script | What it does | Main outputs |
|---|---|---|
| `manning_uncertainty.py` | Monte Carlo (5000 draws, one-at-a-time contributions by input), Bayesian calibration on the 31 measured dates, predictive check on the 35 held-out rating-curve dates, and leave-one-out on the measured dates. | `out/*.csv` |
| `plot_uncertainty_figures.py` | Figures: discharge bands against the gauge, contribution of each input by season, posterior of n and the slope multiplier. | `out/fig1_...png` to `fig3_...png` |

## Data

`data/final_wse_slope_table.csv` (66 dates: WSE, slope, gauge discharge) and `data/master_profile.csv` (cross-section) are included.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Python 3.10 or newer. Set `THESIS_DATA_DIR` to the folder that holds the input data
(default `./data`) and `THESIS_OUTPUT_DIR` where results are written (default `./outputs`).

## Usage

```bash
python manning_uncertainty.py        # about 2 minutes
python plot_uncertainty_figures.py
```
Assumed input errors (datum sd 0.15 m, bed change sd 0.30 m, slope bias 20 %, gauge error 8 % measured and 10 % rating curve) are at the top of the script.

## Results

| | |
|---|---|
| Monte Carlo 90 % band, half-width | about 23 % monsoon, 35 % post-monsoon, 65 % dry season |
| Largest input error | n calibration and slope in the dry season |
| Bayesian predictive 90 % coverage | 100 % on the 35 held-out dates, 90 % on the 31 calibration dates |
| Held-out NSE | 0.89 |
| Leave-one-out NSE (31 measured dates) | 0.67 |

Dry-season n rests on only three measured dates, so its interval is wide (0.025 to 0.053). Slope and n are correlated, which is why they cannot be separated from discharge alone.

![Discharge bands](results/fig1_discharge_bands.png)

## Author

Bijaya Adhikari, M.S. Geography and Anthropology, Louisiana State University.
