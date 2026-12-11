import os
import time
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import streamlit as st


# ==============================================================================
# 1. COMPATIBILITY UNPICKLER & NATIVE PYTORCH MLP ARCHITECTURE
# ==============================================================================
class ProbabilityCalibrator:
    """Compatibility class so pickled calibrators from Colab unpickle cleanly."""
    def __init__(self, method="isotonic"):
        self.method = method
        self.model = None

    def transform(self, probs):
        p = np.clip(probs, 1e-6, 1 - 1e-6)
        if self.model is None:
            return p
        if self.method == "platt":
            logits = np.log(p / (1 - p)).reshape(-1, 1)
            return self.model.predict_proba(logits)[:, 1]
        return self.model.transform(p)


class _RemainderColsList(list):
    """Compatibility fallback for scikit-learn ColumnTransformer across versions."""
    pass


class CompatUnpickler(pickle.Unpickler):
    """Resolves Colab __main__ classes and scikit-learn internal class renames."""
    def find_class(self, module, name):
        if name == "ProbabilityCalibrator":
            return ProbabilityCalibrator
        if name == "_RemainderColsList":
            return _RemainderColsList
        return super().find_class(module, name)


class SupplyChainMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=(64, 32), dropout=0.30):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def resolve_artifact_path(filename):
    """Locate artifact inside paper_artifacts/ or repository root as fallback."""
    candidates = [
        os.path.join("paper_artifacts", filename),
        filename,
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"Artifact '{filename}' not found. Upload it into the repository root or 'paper_artifacts/' folder."
    )


@st.cache_resource
def load_artifacts():
    bundle_path = resolve_artifact_path("deployment_bundle.pkl")
    lgbm_path = resolve_artifact_path("model_lightgbm.pkl")
    mlp_path = resolve_artifact_path("model_mlp.pt")

    with open(bundle_path, "rb") as f:
        bundle = CompatUnpickler(f).load()
    with open(lgbm_path, "rb") as f:
        lgbm = CompatUnpickler(f).load()

    try:
        ckpt = torch.load(mlp_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(mlp_path, map_location="cpu")

    mlp = SupplyChainMLP(
        input_dim=int(ckpt["input_dim"]),
        hidden_dims=tuple(ckpt["hidden_dims"]),
        dropout=float(ckpt["dropout"]),
    )
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.eval()
    return bundle, lgbm, mlp


# ==============================================================================
# 2. PAGE CONFIGURATION & HEADER
# ==============================================================================
st.set_page_config(
    page_title="Pre-Dispatch SLA Risk Simulator",
    layout="centered",
)

st.title("Pre-Dispatch Supply Chain SLA Risk Simulator")
st.caption(
    "Proof-of-Concept Prototype | 100% Pre-Dispatch Feature Parity "
    "(Chronological Order-Grouped Validation, n = 21,783 Test Items)"
)

try:
    bundle, lgbm_model, mlp_model = load_artifacts()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

MARKET_REGION_MAP = {
    "Africa": ["Central Africa", "East Africa", "North Africa", "Southern Africa", "West Africa"],
    "Europe": ["Eastern Europe", "Northern Europe", "Southern Europe", "Western Europe"],
    "LATAM": ["Caribbean", "Central America", "South America"],
    "Pacific Asia": ["Central Asia", "Eastern Asia", "Oceania", "South Asia", "Southeast Asia", "West Asia"],
    "USCA": ["Canada", "East of USA", "South of  USA ", "US Center ", "West of USA "],
}

DOW_LABELS = {
    0: "Monday (0)",
    1: "Tuesday (1)",
    2: "Wednesday (2)",
    3: "Thursday (3)",
    4: "Friday (4)",
    5: "Saturday (5)",
    6: "Sunday (6)",
}

# ==============================================================================
# 3. PRE-DISPATCH INPUT FORM (DEFAULT = EMPIRICALLY VALID TEST ORDER ROW 245)
# ==============================================================================
st.subheader("Pre-Dispatch Order Parameters")

col1, col2 = st.columns(2)

with col1:
    modes = bundle["valid_categories"]["Shipping Mode"]
    default_mode_idx = modes.index("Second Class") if "Second Class" in modes else 0
    ship_mode = st.selectbox("Shipping Mode", modes, index=default_mode_idx)

    valid_days = bundle["valid_mode_days"].get(ship_mode, [1, 2, 4])
    sched_days = st.selectbox("Scheduled Shipping Days (Valid SLA)", valid_days, index=0)

    order_hour = st.slider("Order Placement Hour (0-23)", min_value=0, max_value=23, value=12)
    order_month = st.slider("Order Month (1-12)", min_value=1, max_value=12, value=7)
    order_dow = st.selectbox(
        "Order Day of Week",
        options=list(DOW_LABELS.keys()),
        format_func=lambda x: DOW_LABELS[x],
        index=1,
    )
    qty = st.number_input("Order Item Quantity", min_value=1, max_value=20, value=3, step=1)

with col2:
    markets = bundle["valid_categories"]["Destination Market"]
    default_mkt_idx = markets.index("Europe") if "Europe" in markets else 0
    market = st.selectbox("Destination Market", markets, index=default_mkt_idx)

    all_regions = bundle["valid_categories"]["Destination Region"]
    valid_regions = [r for r in MARKET_REGION_MAP.get(market, all_regions) if r in all_regions]
    if not valid_regions:
        valid_regions = all_regions
    default_reg_idx = valid_regions.index("Western Europe") if "Western Europe" in valid_regions else 0
    region = st.selectbox("Destination Region", valid_regions, index=default_reg_idx)

    depts = bundle["valid_categories"]["Product Department"]
    default_dept_idx = depts.index("Outdoors") if "Outdoors" in depts else 0
    dept = st.selectbox("Product Department", depts, index=default_dept_idx)

    price = st.number_input("Catalog Product Price (USD)", min_value=1.0, max_value=2000.0, value=89.99, step=1.0)
    disc = st.slider("Checkout Discount Rate", min_value=0.0, max_value=0.30, value=0.04, step=0.01)

    engine_choice = st.selectbox(
        "Predictive Engine",
        [
            "LightGBM (Primary Calibrated Engine)",
            "Multi-Layer Perceptron (Compact PyTorch Benchmark)",
        ],
    )

# ==============================================================================
# 4. REAL-TIME RISK EVALUATION & OPERATIONAL TIER MAPPING
# ==============================================================================
if st.button("Evaluate Late Delivery Risk", type="primary", use_container_width=True):
    input_df = pd.DataFrame([{
        "Scheduled Shipping Days": int(sched_days),
        "Order Hour": int(order_hour),
        "After Noon Cutoff": int(order_hour >= 12),
        "Order Month": int(order_month),
        "Order Day of Week": int(order_dow),
        "Is Weekend": int(order_dow >= 5),
        "Order Item Quantity": int(qty),
        "Catalog Product Price": float(price),
        "Checkout Discount Rate": float(disc),
        "Shipping Mode": ship_mode,
        "Destination Market": market,
        "Destination Region": region,
        "Product Department": dept,
    }])

    t0 = time.perf_counter()
    X_enc = bundle["preprocessor"].transform(input_df)

    # Raw probabilities retained for LightGBM & MLP (lowest empirical ECE in Table 4)
    if "LightGBM" in engine_choice:
        final_p = float(lgbm_model.predict_proba(X_enc)[0, 1])
    else:
        with torch.no_grad():
            x_tensor = torch.tensor(X_enc, dtype=torch.float32)
            final_p = float(torch.sigmoid(mlp_model(x_tensor)).item())

    latency_ms = (time.perf_counter() - t0) * 1000.0

    if final_p >= 0.80:
        band = "Critical Risk (>=80%)"
        priority_msg = "Recommended Action: Assign to Top-30% Priority Picking Queue."
        alert_fn = st.error
    elif final_p >= 0.60:
        band = "High Risk (60-80%)"
        priority_msg = "Recommended Action: Flag for Supervisor Dispatch Review."
        alert_fn = st.warning
    elif final_p >= 0.30:
        band = "Moderate Risk (30-60%)"
        priority_msg = "Recommended Action: Standard Queue with Cutoff Monitoring."
        alert_fn = st.info
    else:
        band = "Low Risk (<30%)"
        priority_msg = "Recommended Action: Standard Warehouse Fulfillment."
        alert_fn = st.success

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Late Delivery Probability", f"{final_p * 100:.2f}%")
    m2.metric("Operational Risk Band", band.split(" (")[0])
    m3.metric("Inference Latency", f"{latency_ms:.2f} ms")

    alert_fn(f"**{band}** — {priority_msg}")

    with st.expander("Derived Pre-Dispatch Features & Engine Metadata"):
        st.write({
            "After Noon Cutoff (>=12:00)": bool(order_hour >= 12),
            "Is Weekend": bool(order_dow >= 5),
            "Calibration Mode": "Uncalibrated (Lowest Empirical ECE on Hold-Out Test)",
            "Feature Schema Parity": "13/13 Pre-Dispatch Features (Zero Post-Dispatch Leakage)",
        })
