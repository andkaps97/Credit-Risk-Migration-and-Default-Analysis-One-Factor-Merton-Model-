# Credit Risk Migration and Default Analysis (One-Factor Merton Model)

Analyze credit migration, default clustering, and portfolio tail risk using a one-factor Gaussian Merton/Vasicek framework. The `main.py` script simulates correlated rating migrations, maps them to bond values, and computes VaR and Expected Shortfall for two portfolios (Investment Grade vs High Yield) across multiple correlation scenarios.

## What this script does
- Builds migration thresholds from a historical transition matrix
- Simulates correlated asset values via a one-factor model (systematic + idiosyncratic)
- Applies rating migrations (including default) and maps to bond values with recovery
- Aggregates portfolio values and computes risk metrics (VaR, ES) at 90% and 99.5%
- Compares concentrated (single issuer per rating) vs diversified (100 issuers/rating) portfolios
- Saves a formatted results table to CSV and shows a correlation vs risk plot

## Project structure
- `pythonProject/main.py` — main entry point (this script)
- `pythonProject/credit_risk_results.csv` — output written at the end of a run
- `pythonProject/README.md` — this file

## Requirements
- Python 3.10+ on Windows
- Packages: numpy, pandas, scipy, matplotlib, seaborn

Install with a virtual environment (Windows, Command Prompt):

```
cd "C:\Users\user\Desktop\master qrm\credit risk\assiegmnets\ass1\pythonProject"
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you don't want a venv, you can install directly:
```
python -m pip install numpy pandas scipy matplotlib seaborn
```

## Quick start
Run from the `pythonProject` folder:
```
python main.py
```
Alternatively, from the repository root:
```
python \main.py
```

Outputs:
- Console: comprehensive summary table for both portfolios and both issuer set-ups
- File: `credit_risk_results.csv` (overwritten on each run)
- Plot: VaR/ES vs correlation for Single and Diversified portfolios (window must be closed to finish)

## Key configuration (inside `main.py`)
- Correlation scenarios: `rho_values = [0.001, 0.33, 0.66, 0.999]`
- Simulations: `n_simulations` in `run_*_analysis` calls (default 100,000)
- Diversification: `issuers_per_rating` in `run_diversified_analysis` (default 100)
- Portfolio mix: `portfolio_weights` in `setup_model_parameters()`
- Market inputs: `base_values`, `shocked_values`
- Transition matrix: `transition_matrix` (rows = current rating, columns = next rating)
- Total size: `total_portfolio_value` (Million EUR)

## How it works (model sketch)
- Compute Gaussian thresholds from the transition matrix via inverse CDFs
- Simulate asset drivers: X_i = sqrt(ρ)·Y + sqrt(1−ρ)·ε_i with Y, ε_i ~ N(0,1)
- Assign migrated ratings by locating X_i between thresholds for each issuer
- Map migrated ratings to bond prices; default maps to a fixed recovery (60%)
- Aggregate portfolio values and compute losses vs initial value to get VaR/ES

## Reproducibility and performance
- Random seed is fixed (`np.random.seed(42)`) for repeatability
- Increasing `n_simulations` improves stability but costs time/CPU and memory

## Troubleshooting
- Plot window doesn’t appear: ensure you’re not in a headless environment; if running headless, set a non-interactive backend (e.g., `MPLBACKEND=Agg`) or comment out `plt.show()`
- Long runtimes: reduce `n_simulations`, or run only a subset of `rho_values`
- Package errors: re-run `python -m pip install -r requirements.txt` after activating the venv

## References
- Merton (1974), Vasicek (1987), Basel II/III credit risk frameworks


