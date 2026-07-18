# Dengue outbreak forecasting model

First iteration of a leakage-safe dengue forecasting pipeline, plus a separate
Puerto Rico-wide operational case forecaster and outbreak detector that refresh
from public APIs.

The project compares two related goals:

- Weekly case-count forecasting, where the main score is mean absolute error (MAE).
- Outbreak alerting, where recall and precision matter more than raw case-count MAE.

## Current results

These results come from expanding-window validation by city. Each validation year is predicted recursively: after the first validation week, earlier model predictions are fed back into the case-lag features instead of using hidden future case counts.

| Output | Overall MAE | Normal-week MAE | Outbreak-week MAE | Best use |
| --- | ---: | ---: | ---: | --- |
| Single-stage baseline | 11.68 | 5.92 | 31.69 | Simple reference forecast |
| Two-stage MAE policy | **11.09** | **4.51** | 33.93 | Best weekly case-count forecast |
| Two-stage recall policy | 11.68 | 8.68 | **22.11** | More outbreak-sensitive alerting |

Alert metrics for the recall-focused policy:

- Outbreak recall: **51.6%**
- Alert precision: **31.6%**

That means the alert policy catches about 52 of every 100 actual outbreak weeks, and about 32 of every 100 alerts correspond to actual outbreak weeks.

### Puerto Rico-wide operational baseline

The current Puerto Rico-wide champion was trained through **May 18, 2026** on
**385 complete official weeks**. Its expanding-time validation results are:

| Model available at prediction time | Precision | Recall | F1 | PR-AUC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weather only | 77.6% | **100.0%** | 0.874 | 0.792 | 0.174 |
| Weather + delayed case history (8-week validation delay) | 80.0% | 90.7% | 0.850 | 0.788 | 0.172 |
| Weather + eight exact recent case weeks | **83.5%** | 99.0% | **0.906** | **0.873** | **0.163** |

The same held-out weeks are also used to evaluate weekly case-count forecasts.
P50 is the median prediction and is the point forecast scored with MAE.

| Case forecast available at prediction time | Overall MAE | Normal-week MAE | Outbreak-week MAE | Persistence reference* |
| --- | ---: | ---: | ---: | ---: |
| Weather only | 57.73 | 18.53 | 69.04 | Not available live |
| Weather + delayed case history (8-week validation delay) | 23.99 | 12.96 | 27.18 | 23.99 |
| Weather + eight exact recent case weeks | **10.79** | **6.81** | **11.94** | 10.90 |

The recent-case model predicts a time-calibrated change from last week's count.
The delayed model is trained across simulated 4–12 week reporting delays and
validated at eight weeks. Its learned P50 corrections did not beat carrying the
latest delayed report forward, so the guarded policy uses that report as P50;
the classifier and P80/P90 range still use weather, case trends, report age, and
hospitalizations. This is much more useful than the weather-only 57.73 MAE, but
it remains weaker than having exact recent reports.

\*Persistence repeats the latest report available to that variant: t-1 for the
exact model and t-8 for the delayed validation scenario.

These are held-out historical results from only 125 validation rows. They are
useful for comparing model versions, but they are not a clinical validation or
an official outbreak declaration. Live performance will accumulate in
`data/operational/monitoring/latest_metrics.json` as target weeks become final.

## Project structure

```text
dengue-forecasting-model/
├── docs/
│   └── model-explainer.html
├── config/
│   └── operations.json
├── data/operational/
│   ├── cases/
│   ├── monitoring/
│   └── predictions.csv
├── models/operational/pr/
│   ├── champion.joblib
│   ├── champion.json
│   ├── history.jsonl
│   └── validation_predictions.csv
├── notebooks/
│   └── dengue_forecasting_model.ipynb
├── src/
│   ├── continuous_pipeline.py
│   ├── dengue_forecast_model.py
│   ├── near_realtime_outbreak_detection.py
│   ├── official_case_data.py
│   └── puerto_rico_operational.py
├── tests/
├── .github/workflows/
│   ├── monthly-guarded-retraining.yml
│   └── weekly-operational-update.yml
├── requirements.txt
└── README.md
```

## Model architecture

The pipeline has two model families:

1. **Single-stage model**
   - Trains one regressor to directly predict weekly dengue cases.
   - Uses weather, seasonality, and previous case-count features.
   - Serves as the baseline.

2. **Two-stage model**
   - First predicts whether a week looks outbreak-like.
   - Then chooses between:
     - a normal-week case-count model, and
     - an outbreak/near-outbreak case-count model.
   - Uses two decision policies:
     - an MAE-focused gate for best overall case-count accuracy;
     - a recall-focused gate for catching more outbreak weeks.

## What was fixed from the earlier notebook

- Weather lags are separated from case lags.
- `cases_lag_1` remains the previous week’s case count instead of being accidentally shifted by a global weather delay.
- Missing values are handled inside each temporal fold to reduce preprocessing leakage.
- Validation is recursive, matching the real forecasting scenario more closely.
- Expanding-window validation replaces a single 80/20 split.
- Outbreak thresholds are seasonal, not one city-wide cutoff.
- Classifier probabilities are calibrated with time-based out-of-fold predictions.
- The two-stage model uses hard policy gates instead of averaging normal and outbreak predictions.

## Data source

The code reads public DrivenData DengAI training files directly from:

```text
https://s3.amazonaws.com/drivendata/data/44/public
```

No Kaggle API credentials are required.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/dengue_forecast_model.py
```

The script prints fold-level, city-level, and overall model metrics.

## Near-real-time outbreak detection

The separate live detector keeps the historical dengue case labels and model
architecture, but rebuilds the weather history with Open-Meteo before training.
This avoids asking a model trained on the competition's weather definitions to
interpret values produced by a different API.

For each city, the live program:

1. Loads the historical DengAI case dates and counts.
2. Downloads matching historical Open-Meteo weather and caches it locally.
3. Defines outbreak labels using seasonal thresholds calculated from earlier
   years only.
4. Trains and time-calibrates a weather-only outbreak classifier.
5. Trains a second classifier that also uses recent case lags.
6. Downloads recent conditions and a 16-day Open-Meteo forecast.
7. Scores the current city-specific week and the following week.

Run both cities:

```bash
python src/near_realtime_outbreak_detection.py --city all
```

The first run downloads the historical data, performs time-based calibration,
and saves versioned fitted detectors, so it can take several minutes. Later
runs load compatible models from `.cache/near_realtime/`; live forecast
responses are still refreshed after six hours. Detailed alert rows are saved to
`outputs/near_realtime_outbreak_alerts.csv`.

### Optional recent cases

Add a CSV when recent official case reports are available:

```bash
python src/near_realtime_outbreak_detection.py \
  --city sj \
  --recent-cases data/recent_cases.csv
```

The CSV format is:

```csv
city,week_start_date,total_cases
sj,2026-05-11,18
sj,2026-05-18,21
```

The example is abbreviated; supply at least eight consecutive weekly rows for
the city if you want the current-week prediction to use case-lag features.

The case-aware classifier is used only when the file contains all eight exact
weekly counts immediately preceding a scored week. If even one required week is
missing, that row is explicitly labeled `weather_only`. This prevents delayed
case reporting from becoming a hidden or fabricated input.

Useful options:

```text
--weeks-ahead 0       Score only the current week
--alert-gate 0.35     Override the time-selected probability cutoff
--target-recall 0.80  Set the recall goal used to select the cutoff
--refresh             Redownload historical and live inputs
--output PATH         Choose the output CSV location
```

The live output includes the probability, alert gate, model variant, held-out
precision/recall/F1, weather cache state, forecast-day count, recent-case age,
and the historical seasonal case threshold. A stale API cache is labeled
`stale_fallback` rather than being silently presented as fresh data.

## Puerto Rico-wide continuous pipeline

The operational geography is all of Puerto Rico, not only San Juan. The old
San Juan and Iquitos model remains available as a historical benchmark, but it
is not reused for Puerto Rico-wide predictions because it learned a different
target population.

### Inputs

- Official case labels come from the Puerto Rico Department of Health's
  [`arbovirus_cases_summary` catalog](https://biostatistics.salud.pr.gov/swagger/index.html).
  Daily PCR and IgM counts are added, hospitalizations are retained, and values
  are aggregated into complete Monday–Sunday weeks. Missing dates make a week
  incomplete rather than silently becoming zero cases.
- Weather comes from [Open-Meteo](https://open-meteo.com/) at San Juan, Arecibo,
  Mayagüez, Ponce, Caguas, and Fajardo. Inputs include temperature, total rain,
  rainy hours, wet-day count, maximum daily rain, humidity, dew point, shallow
  soil moisture, and evapotranspiration. The code spatially averages most fields
  and preserves island sampled temperature extremes. Every point must be
  complete for a daily island row to be used.
- The Peru open-data catalog is checked for the legacy Iquitos experiment. Its
  large official CSV currently requires a manual download, which can be
  normalized with `import-peru`; it does not affect the Puerto Rico model.

### Outbreak definition

An actual outbreak week is a week whose official total cases are at or above
the historical 75th percentile for that part of the year. The threshold uses a
five-week seasonal neighborhood: the target week, two nearby weeks before, and
two after. During validation, thresholds are calculated only from earlier
years. This is a statistical research label, not the Department of Health's
official declaration process.

### Training and prediction policy

The pipeline trains two model families for each data-availability scenario:

- A calibrated classifier estimates outbreak probability and applies an alert
  gate chosen on time-held-out data.
- Three quantile regressors estimate P50, P80, and P90 weekly cases. P50 is the
  main MAE forecast; P80 and P90 show progressively more cautious upper values.

There are three variants of both model families:

1. `weather_only`, which is always usable.
2. `weather_plus_delayed_cases`, used when an older report and eight contiguous
   weeks ending at that report are available. Training simulates report ages
   from 4–12 weeks; headline validation uses an eight-week delay.
3. `weather_plus_recent_cases`, used only when all eight exact prior official
   weeks are present. Live routing prefers exact cases, then delayed cases, then
   weather only.

Case-aware regressors predict a change from the latest usable report. A nested
time split shrinks uncertain changes, and P50 falls back to persistence when
held-out corrections are worse. Time-calibrated upper cushions preserve useful
P80/P90 ranges. On held-out data, delayed P80/P90 covered 76.0%/81.6% and exact
recent P80/P90 covered 76.8%/83.2%; these remain research ranges rather than
guaranteed statistical intervals.

The latest four weeks are considered provisional and cannot become retraining
labels. Monthly retraining also waits for at least 13 newly finalized weeks.
The candidate replaces the champion only if every guardrail passes:

- precision falls by no more than 0.03;
- recall falls by no more than 0.03;
- PR-AUC falls by no more than 0.02; and
- Brier score rises by no more than 0.02;
- case MAE rises by no more than 10% for each data-availability variant;
- outbreak-week MAE rises by no more than 15% for each variant; and
- each case-aware P50 stays within 5% of its matching persistence baseline.

This is scheduled retraining, not an uncontrolled model that continuously
changes itself after every prediction.

### Run the operational flow locally

```bash
# Refresh official cases and source status only
python src/continuous_pipeline.py ingest

# Weekly official-data refresh, two predictions, and outcome monitoring
python src/continuous_pipeline.py weekly

# Candidate retraining plus guarded promotion, prediction, and monitoring
python src/continuous_pipeline.py monthly

# Recalculate monitoring metrics without downloading weather
python src/continuous_pipeline.py monitor

# Optional legacy Iquitos official-data import
python src/continuous_pipeline.py import-peru --csv /path/to/peru_dengue.csv
```

Useful reproducibility options are `--as-of YYYY-MM-DD` and `--refresh`.

### GitHub Actions and bot commits

`weekly-operational-update.yml` runs every Wednesday and
`monthly-guarded-retraining.yml` runs on the first day of each month. Each job:

1. installs the pinned minimum dependencies;
2. runs all offline tests;
3. executes the appropriate pipeline command; and
4. commits only versioned operational data, reports, and champion artifacts as
   `github-actions[bot]`.

The repository must allow GitHub Actions **read and write** workflow permission
for bot commits. Branch rules must also allow this workflow to update the
default branch; otherwise the safe alternative is to change the final workflow
step to open a pull request.

Run the offline tests with:

```bash
python -m unittest discover -s tests -v
```

## Model explainer

- Open [the Puerto Rico API model explainer](docs/puerto-rico-api-model-explainer.html)
  for the current operational architecture, prediction-versus-actual graph,
  MAE and alert charts, live example, limitations, and links to relevant files.
- Open [the historical city-model explainer](docs/model-explainer.html) for the
  earlier San Juan/Iquitos experiment.

The API explainer is self-contained and is regenerated from the committed
champion and validation artifacts with:

```bash
python src/generate_api_model_explainer.py
```

## Caveats

This is a research/learning model, not a production public-health alert system. The outbreak label is a statistical definition based on historical seasonal case counts, not an official epidemiological declaration.
