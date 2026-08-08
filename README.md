# EFG-RXGB Dam-Breach Parameter Estimator

A single-page Streamlit research prototype for estimating peak discharge (`Qp`) and average breach width (`Bave`) from `hd`, `hw`, `hb`, `S`, and `Vw`.

## Included functions

- empirical, Direct XGBoost, and EFG-RXGB predictions;
- empirical-plus-residual prediction decomposition;
- input applicability diagnosis against the 40 development cases;
- single-case and CSV batch prediction;
- downloadable results with model version metadata;
- responsive one-page layout with a local background asset.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and place the contents of this directory at its root.
2. Confirm that `models/`, `assets/`, `.streamlit/config.toml`, and `requirements.txt` are committed.
3. In Streamlit Community Cloud, select the repository and set the main file to `app.py`.
4. Deploy. No secrets or database configuration are required.

## Model regeneration

The committed model files are ready for deployment. To regenerate them from the manuscript workspace:

```bash
python train_and_export_models.py
python tests/test_predictor.py
```

The training script expects the frozen development data and selected hyperparameters in the parent manuscript workspace. It is not needed on Streamlit Cloud.

## Input CSV

Required columns:

```text
hd,hw,hb,S,Vw
```

All inputs must be numeric and positive.

## Scope

This application provides preliminary dam-breach parameter estimates. Applicability messages describe whether inputs lie within the development-data range; they are not prediction intervals or uncertainty estimates.
