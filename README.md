# Istanbul Weather Forecasting MLOps Project

This project is an end-to-end MLOps pipeline for weather forecasting using
Meteostat, scikit-learn, XGBoost, and MLflow.

The system predicts:

- Next-day minimum and maximum temperature
- Next-day weather category: `sunny`, `rainy`, `cloudy`, or `windy`

The project demonstrates experiment tracking, model training, hyperparameter
tuning, model registry, deployment, and monitoring.

## Dataset

Data source: Meteostat daily historical weather data

- City: Istanbul
- Station ID: `17060`
- Start date: `2018-01-01`
- End date: current day

The raw Meteostat observations are transformed into supervised learning targets:

- `target_tmin`
- `target_tmax`
- `target_category`

Weather categories are rule-based labels created from precipitation, wind speed,
cloud cover, sunshine, and temperature.

## Project Structure

```text
weather_prediction.py                 Main training and forecasting pipeline
weather_mlops/config.py                Project settings and paths
weather_mlops/data.py                  Meteostat loading and feature engineering
weather_mlops/temperature_model.py     Random Forest temperature regressor
weather_mlops/category_model.py        XGBoost category classifier
weather_mlops/artifacts.py             Plots, reports, and MLflow artifacts
weather_mlops/monitoring.py            Simulated production monitoring
weather_mlops/tuning.py                XGBoost hyperparameter tuning
weather_mlops/registry.py              MLflow Model Registry alias promotion
weather_mlops/deploy.py                MLflow serving deployment helper
```

Generated folders:

```text
data/          Raw and processed datasets
artifacts/     Local plots, reports, and monitoring CSV files
mlruns/        MLflow artifact store
deployment/    Sample serving request files
```

## Installation

```powershell
pip install -r requirements.txt
```

## Run the Main Pipeline

```powershell
python weather_prediction.py
```

This will:

1. Download Istanbul weather data from Meteostat
2. Build features and next-day targets
3. Train the Random Forest temperature model
4. Train the tuned XGBoost category model
5. Log models, metrics, and artifacts to MLflow
6. Register model versions
7. Run monitoring on the last 30 labeled days
8. Print a recursive next-week forecast

## MLflow UI

Start the MLflow UI:

```powershell
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open:

```text
http://127.0.0.1:5000
```

Experiment name:

```text
weather_forecasting_meteostat_istanbul
```

Important runs:

```text
temperature_range_random_forest
weather_category_xgboost
monitoring_last_30_days
tuning_xgboost_category_summary
```

## Models

### Temperature Range Model

Model:

```text
Random Forest multi-output regressor
```

Targets:

```text
target_tmin
target_tmax
```

Metrics:

```text
mae_tmin
mae_tmax
rmse_temperature
r2_temperature
```

Artifacts:

```text
temperature_feature_importance.png
temperature_actual_vs_predicted_lines.png
```

### Weather Category Model

Model:

```text
Weighted XGBoost classifier
```

Target:

```text
target_category
```

Metrics:

```text
accuracy
f1_macro
```

Artifacts:

```text
category_xgboost_confusion_matrix.png
category_xgboost_feature_importance.png
category_xgboost_classification_report.txt
```

## Latest Metrics

Example metrics from the latest verified run:

```text
Temperature model:
mae_tmin = 1.36
mae_tmax = 1.75
rmse_temperature = 2.04
r2_temperature = 0.916

Category model:
accuracy = 0.473
f1_macro = 0.439
```

The category task is harder because the dataset is imbalanced:

```text
sunny   68.47%
rainy   16.74%
windy    8.62%
cloudy   6.17%
```

## Hyperparameter Tuning

Run XGBoost tuning:

```powershell
python -m weather_mlops.tuning
```

This logs every trial to MLflow:

```text
tuning_xgboost_category_trial_1
tuning_xgboost_category_trial_2
...
tuning_xgboost_category_summary
```

Best tuned parameters used by the production category model:

```text
n_estimators = 250
max_depth = 4
learning_rate = 0.05
subsample = 0.85
colsample_bytree = 0.85
```

## Monitoring

Monitoring is simulated using the last 30 labeled days as recent incoming data.

It logs:

```text
monitoring_mae_tmin
monitoring_mae_tmax
monitoring_rmse_temperature
monitoring_category_accuracy
monitoring_category_f1_macro
```

It also saves:

```text
monitoring_last_30_days_predictions.csv
```

This file compares recent actual values against model predictions.

## Model Registry

The main pipeline registers:

```text
istanbul_temperature_range_model
istanbul_weather_category_xgboost_model
```

Promote the latest versions to production:

```powershell
python -m weather_mlops.registry
```

Production model URIs:

```text
models:/istanbul_temperature_range_model@production
models:/istanbul_weather_category_xgboost_model@production
```

## Deployment

Print serving commands and create sample request files:

```powershell
python -m weather_mlops.deploy
```

Serve the temperature model:

```powershell
python -m mlflow models serve -m "models:/istanbul_temperature_range_model@production" -p 5001 --no-conda
```

Serve the category model:

```powershell
python -m mlflow models serve -m "models:/istanbul_weather_category_xgboost_model@production" -p 5002 --no-conda
```

Test temperature serving:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:5001/invocations -Method Post -ContentType 'application/json' -InFile deployment\sample_prediction_request.json
```

Test category serving:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:5002/invocations -Method Post -ContentType 'application/json' -InFile deployment\sample_prediction_request.json
```

The category model returns an encoded class number. Use:

```text
deployment/category_label_mapping.json
```

to map the number back to:

```text
cloudy
rainy
sunny
windy
```

## Example Forecast Output

```text
Recursive next-week forecast after latest Meteostat day:
date        predicted_tmin  predicted_tmax  predicted_category
2026-05-30  15.0            21.6            rainy
2026-05-31  14.9            21.1            rainy
2026-06-01  14.6            21.3            rainy
```

## Syntax Check

```powershell
python -m compileall weather_prediction.py weather_mlops
```

## Summary

This project satisfies the main MLflow lifecycle requirements:

- Dataset selection and feature engineering
- Experiment tracking
- Model training
- Hyperparameter tuning
- Model registry
- Model deployment
- Performance monitoring
