# Inflation Forecasting with Regularized Regression and Random Forests

A macro-financial pipeline that ingests ~48 monthly-resampled economic and
market time series (December 2006–present), engineers a model-ready
feature set, and compares a linear baseline, regularized regression
(Ridge, Lasso, and Elastic Net, each in both a fixed-hyperparameter and a
cross-validated form), and a Random Forest benchmark, for forecasting
month-over-month CPI change.

## Background

The project started from a simple question: how much of month-to-month
inflation can actually be explained by observable macro and financial
variables, once you move past a textbook CPI equation, and can machine
learning models meaningfully predict its future movements? It was an
independent project driven by curiosity rather than university
coursework, and the motivation throughout was to learn machine learning
from scratch by testing that question hands-on. Every technique used
here, multi-frequency time series cleaning, regularized regression,
cross-validation, was learned specifically for this project.

Data came from two sources: **Bloomberg Terminal** for a portion of the
market series, and **FRED** (Federal Reserve Economic Data) for many of
the core macro series (CPI, PPI, GDP, unemployment, and others). The raw
data itself isn't included in this repository, see the Data section
below, but the full process is documented through the code. The merged
dataset covers December 2006 onward.

The approach followed a deliberate progression:

1. **Ingest and merge** ~48 individual series, each with its own native
   reporting frequency, onto a common monthly calendar, filling the gap
   between series that report quarterly or annually and the monthly grid
   the model needs.
2. **Descriptive statistics and a full correlation matrix**, as a sanity
   check to get a feel for which variables move together before touching
   any model.
3. **Feature engineering**, since a price level, a rate, and a flow
   variable each need different treatment to be economically meaningful
   as model inputs (see below).
4. **Modeling**, starting with a plain linear baseline (OLS), then moving
   through regularized linear models, Ridge, Lasso, and Elastic Net,
   each first with manually chosen hyperparameters and then with a
   cross-validated version, to see whether penalizing complexity and
   automating model selection actually improved out-of-sample behavior.
5. **Random Forest** as a non-linear benchmark against all of the above.

Parts of the codebase (mainly PDF report generation and plotting
boilerplate) were developed with AI assistance, reviewed and adapted by
me. The modeling choices, feature engineering logic, and economic
reasoning behind the pipeline are my own.

## What the pipeline actually does

```
Stage 1  src/01_ingest_and_merge.py       Load ~48 series, resample to monthly, merge
Stage 2  src/02_correlation_analysis.py   Descriptive stats + correlation matrix
Stage 3  src/03_feature_engineering.py    Levels -> % change / diff / GDP ratio
Stage 4  src/models/*.py                  Fit + evaluate 8 models (9 scripts: LassoCV has a second, diagnostics-extended version)
```

Each stage's output feeds the next; each model script in `src/models/` is
independent and can be run on its own once Stage 3 has produced
`data/processed/transformed_for_inflation_model.xlsx`.

### Feature engineering logic

Not every variable is transformed the same way:

- **Price/level series** (oil, gold, FX rates, PMI, CPI itself, etc.) →
  percent change, since what matters for a level variable is its rate of
  change, not its absolute level.
- **Rate/yield series** (SOFR, Treasury yields, breakeven inflation) →
  first difference, since these are already rates; a "percent change of a
  percentage" is not economically meaningful.
- **Flow series** (tax revenue, corporate profits, trade flows, federal
  debt, etc.) → expressed as a ratio to nominal GDP, so the pipeline
  captures fiscal/economic scale relative to the size of the economy
  rather than raw nominal growth.
- A few series (Fed funds target rate bounds, house price change) are
  already in a directly usable unit and are passed through unchanged.

Some source series are natively quarterly or annual and were forward-filled
to monthly during Stage 1. For those, a "block" transform is used in Stage
3 (e.g. `block_pct_change`) so the change is computed once per actual
reporting period, rather than naively differencing across months that all
carry the same forward-filled value.

### Models

| Model | Script | Notes |
|---|---|---|
| OLS | `models/ols.py` | Baseline, min-max scaled features, full statsmodels summary |
| Ridge | `models/ridge.py` | Fixed alpha, robustly scaled |
| RidgeCV | `models/ridge_cv.py` | Alpha selected via `TimeSeriesSplit` CV |
| Lasso | `models/lasso.py` | Fixed alpha, robustly scaled |
| LassoCV | `models/lasso_cv.py` | Alpha selected via `TimeSeriesSplit` CV |
| LassoCV + diagnostics | `models/lasso_residual_diagnostics.py` | Adds Q-Q plot, residual histogram, residuals-over-time |
| Elastic Net | `models/elastic_net.py` | Fixed alpha / l1_ratio |
| Elastic Net CV | `models/elastic_net_cv.py` | Alpha and l1_ratio selected via 5-fold CV |
| Random Forest | `models/random_forest.py` | Non-linear benchmark; reports feature importances |

All nine scripts use the same full feature set (44 engineered variables).
The three PPI-related series (`PPI_pct`, `PPI_Retail_Trade_Industries_pct`,
`PPI_Total_Manufacturing_Industr_pct`) consistently emerged as dominant
predictors across models, which raised an obvious question: are they
genuinely informative, or are they just acting as close statistical
cousins of CPI itself, co-moving with it closely enough to be a proxy
rather than an independent signal? To check, an earlier development pass
re-ran a subset of models with those three columns removed. Performance
dropped substantially rather than staying flat (e.g. Random Forest test
R² fell from 0.70 to 0.54 with the same underlying data), which argues
against pure collinear redundancy, if PPI were just standing in for CPI,
removing it should have cost the model little once the remaining 41
variables compensated. The scripts here use the full feature set as the
primary approach, with that robustness check documented here rather than
kept as a permanent code path.

`TimeSeriesSplit` is used (rather than a plain shuffled k-fold) wherever
the script also does a train/test split, since shuffled CV would leak
future observations into training folds on time-series data. The plain
Random Forest and one LassoCV variant use standard k-fold, matching how
they were originally built; this is a reasonable simplification but a
real limitation if you plan to extend this into an actual forecasting
tool rather than an exploratory comparison.

Each model script writes a short PDF report (coefficients/feature
importances, key statistics, diagnostic plots where relevant) to
`reports/`.

### Sample reports

Since the raw dataset can't be published (see Data section below), actual
output from a real run is included instead, so the results are visible
without needing your own data source. `sample_reports/` contains real PDF
output for six of the nine models, each with the full 44-feature set
(`with_ppi/`) and with the three PPI columns removed (`without_ppi/`),
matching the robustness check described above:

- Elastic Net, Elastic Net CV
- RidgeCV
- LassoCV
- OLS
- Random Forest

Reports for plain Ridge, plain Lasso (fixed alpha, non-CV versions), and
the LassoCV residual-diagnostics variant weren't preserved from the
original development machine and aren't included here; the scripts
themselves are complete and will regenerate them given the same data.

## Data

**Raw data is not included in this repository.** The source workbook
(`data/raw/Data Source.xlsx`) draws in part on Bloomberg Terminal data,
which cannot be redistributed under Bloomberg's terms of use.

To run this pipeline yourself, you would need to supply your own
`Data Source.xlsx` with one sheet per series (see the `SERIES_META` list
in `src/01_ingest_and_merge.py` for the expected sheet names and a
two-column `Date` / value layout). Most of the underlying series are
available from public sources such as [FRED](https://fred.stlouisfed.org/)
(Federal Reserve Economic Data) — CPI, PPI, Treasury yields, M2, SOFR, and
most of the macro aggregates used here are all published there free of
charge. FX rates and equity/commodity indices are available from a range
of free market-data APIs.

## Setup

```bash
pip install -r requirements.txt
```

Place your own `Data Source.xlsx` in `data/raw/`, then run the pipeline
in order:

```bash
cd src
python 01_ingest_and_merge.py
python 02_correlation_analysis.py
python 03_feature_engineering.py
python models/ridge.py          # or any other model script
```

## Known limitations

- The economic transformations (percent-change vs. difference vs.
  GDP-ratio) are a defensible starting point, not a claim of optimality;
  a more rigorous version would test stationarity (e.g. ADF tests) per
  series rather than assuming the transform based on the variable type.
- Model comparison here is based on in-sample and simple train/test R²,
  not a rigorous out-of-sample forecasting evaluation (e.g. walk-forward
  validation), so results should be read as a methodology comparison,
  not a production forecasting claim.
- Column naming needs to stay in sync between `01_ingest_and_merge.py`
  and `03_feature_engineering.py` by hand; an earlier version of this
  pipeline had one series silently dropped due to a naming mismatch
  between stages, which is now fixed but is worth knowing if you extend
  the series list.

## Repository structure

```
inflation-forecasting/
├── data/
│   ├── raw/            (place Data Source.xlsx here — not included)
│   └── processed/      (pipeline outputs land here automatically)
├── reports/             (generated PDF reports and plots land here automatically)
├── sample_reports/       Real output from an actual run (6 of 9 models)
│   ├── with_ppi/
│   └── without_ppi/
├── src/
│   ├── config.py         Central path configuration
│   ├── features.py       Shared feature list + data loader
│   ├── report_utils.py   Shared PDF/plot report builder
│   ├── 01_ingest_and_merge.py
│   ├── 02_correlation_analysis.py
│   ├── 03_feature_engineering.py
│   └── models/
│       ├── ols.py
│       ├── ridge.py
│       ├── ridge_cv.py
│       ├── lasso.py
│       ├── lasso_cv.py
│       ├── lasso_residual_diagnostics.py
│       ├── elastic_net.py
│       ├── elastic_net_cv.py
│       └── random_forest.py
├── requirements.txt
└── README.md
```
