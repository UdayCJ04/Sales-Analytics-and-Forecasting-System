# Sales Forecasting & Analytics System

A modular, end-to-end retail sales analytics and forecasting application built on the Kaggle **Store Sales - Time Series Forecasting** dataset (Corporación Favorita, Ecuador).

## Project Objectives

- Analyze historical retail sales trends across stores, product families, regions, promotions, and holidays.
- Build and compare classical statistical time-series models (**ARIMA**, **SARIMA**) and gradient-boosted trees (**XGBoost**) using strict chronological validation without data leakage.
- Present historical insights, model comparisons, and 30/60/90-day forecasts in an interactive **Streamlit** dashboard.

## Directory Structure

```text
.
├── config/
│   └── settings.yaml              # Relative paths and project parameters
├── data/
│   ├── raw/                       # Original Kaggle CSV files (unmodified)
│   └── processed/                 # Cleaned and feature-engineered datasets
├── dashboard/                     # Streamlit application (Stage 9)
├── docs/
│   ├── PROJECT_ARCHITECTURE.md    # System design and data-flow reference
│   └── learning-notes/            # Per-module reverse-engineering guides
├── models/                        # Serialized trained model artifacts
├── notebooks/                     # Exploratory and experimental notebooks
├── reports/
│   └── figures/                   # Saved charts and evaluation tables
├── src/
│   ├── data/                      # Data loading and preprocessing
│   ├── analysis/                  # Exploratory data analysis
│   ├── features/                  # Leak-free time-series feature engineering
│   ├── models/                    # ARIMA, SARIMA, and XGBoost implementations
│   ├── evaluation/                # Metrics (MAE, RMSE, MAPE) and validation
│   └── visualization/             # Reusable Matplotlib/Seaborn/Plotly charts
├── tests/                         # Unit and smoke tests
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup Instructions

### 1. Create a Virtual Environment

Python **3.12** (or **3.11 / 3.13**) is recommended for pre-built binary wheel compatibility across `xgboost`, `statsmodels`, `scikit-learn`, and `streamlit`.

Using `uv` (installed on this system):

```powershell
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Or using standard `venv` + `pip`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Tests

```powershell
python -m unittest discover -s tests
# or once pytest is installed:
pytest
```

## Development Stages

- [x] **Stage 1:** Environment inspection & project structure setup
- [ ] **Stage 2:** Dataset acquisition & initial inspection
- [ ] **Stage 3:** Data loading & preprocessing
- [ ] **Stage 4:** Exploratory data analysis
- [ ] **Stage 5:** Feature engineering
- [ ] **Stage 6:** ARIMA & SARIMA forecasting models
- [ ] **Stage 7:** XGBoost forecasting model
- [ ] **Stage 8:** Model evaluation & comparison
- [ ] **Stage 9:** Streamlit dashboard
- [ ] **Stage 10:** End-to-end testing & documentation
