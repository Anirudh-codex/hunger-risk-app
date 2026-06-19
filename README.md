# Hunger Risk Classification System — Streamlit App

ML-based hunger risk classification using Logistic Regression, trained on
Global Hunger Index data (2000–2023).

## Files
- `streamlit_app.py` — the app (Dashboard + Predictor tabs)
- `hunger_model.pkl`, `scaler.pkl`, `label_encoder.pkl` — trained model artifacts
- `dataset.csv` — country GHI data
- `requirements.txt` — dependencies

## Run locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repo (e.g. `hunger-risk-app`).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **New app**, pick the repo, branch `main`, and set
   **Main file path** to `streamlit_app.py`.
4. Click **Deploy**.

Note: a fix was applied during conversion — the model was trained on 7
features (Rank, 2000, 2008, 2015, 2023, abs_change, pct_change), but the
original Flask `/predict` route only sent 5. The Streamlit app now computes
`abs_change` and `pct_change` correctly before scaling/predicting.
