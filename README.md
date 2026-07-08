# Dengue outbreak forecasting model

First iteration of a leakage-safe dengue forecasting pipeline for the DrivenData DengAI data.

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

## Project structure

```text
dengue-forecasting-model/
├── docs/
│   └── model-explainer.html
├── notebooks/
│   └── dengue_forecasting_model.ipynb
├── src/
│   └── dengue_forecast_model.py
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

## Model explainer

Open [docs/model-explainer.html](docs/model-explainer.html) in a browser for a plain-language visual explanation of the model architecture and results.

## Caveats

This is a research/learning model, not a production public-health alert system. The outbreak label is a statistical definition based on historical seasonal case counts, not an official epidemiological declaration.
