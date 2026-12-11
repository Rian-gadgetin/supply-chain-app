# Pre-Dispatch Supply Chain Late Delivery Risk Prediction

Proof-of-concept decision support repository accompanying the empirical study on leakage-free, pre-dispatch supply chain SLA risk prediction using calibrated tree ensembles and neural networks under capacity-constrained warehouse prioritization.

## Methodological Highlights
- **Leakage-Free Validation:** Chronological order-grouped partitioning (70% training, 10% calibration, 20% unseen hold-out test; zero `Order Id` overlap across splits).
- **Strict Pre-Dispatch Feature Governance:** Uses 13 features strictly available at order checkout, excluding post-dispatch financial outcomes (`Benefit per order`, `Sales per customer`, and realized shipping duration).
- **Natural Prior Preservation & Calibration Audit:** Evaluates uncalibrated, Platt-scaled, and isotonic-calibrated probability estimates using Brier Score and Expected Calibration Error (ECE).
- **Capacity-Constrained Prioritization:** Evaluates operational utility via Top-K% warehouse intervention budgets (Precision@K, Recall@K, and Lift) alongside McNemar's paired test and computational efficiency profiling.

## Repository Structure
```text
.
├── app.py                              # Streamlit proof-of-concept simulator (13-feature parity)
├── requirements.txt                    # Python dependencies (CPU-optimized PyTorch)
├── packages.txt                        # Linux OpenMP dependency for LightGBM
├── .streamlit/
│   └── config.toml                     # Clean Light Mode theme for journal figures
├── LOOKER_STUDIO_SETUP_GUIDE.md        # Calculated fields & dashboard blueprint
└── paper_artifacts/
    ├── deployment_bundle.pkl           # Preprocessor, valid categories, calibration metadata
    ├── model_lightgbm.pkl              # Trained LightGBM model
    └── model_mlp.pt                    # Trained PyTorch MLP weights (64-32 architecture)
```

## Deployment on Streamlit Community Cloud
1. Upload `deployment_bundle.pkl`, `model_lightgbm.pkl`, and `model_mlp.pt` (from `paper_artifacts_final.zip`) into `paper_artifacts/`.
2. Push this repository to GitHub (Public).
3. Open [share.streamlit.io](https://share.streamlit.io), select this repository, set main file path to `app.py`, and click **Deploy**.

## Local Execution (Optional)
```bash
pip install -r requirements.txt
streamlit run app.py
```
