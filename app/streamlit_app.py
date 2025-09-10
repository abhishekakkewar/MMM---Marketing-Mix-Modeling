from __future__ import annotations

import io
from typing import Dict, List

import numpy as np
import pandas as pd
import streamlit as st

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.features.transformers import apply_channel_transforms
from src.features.preprocess import build_feature_matrix, scale_features
from src.modeling.model import fit_ridge_mmm
from src.modeling.evaluation import decompose_contributions, summarize_channel_contributions
from src.optimization.budget_optimizer import ChannelTransformParams, optimize_budget
from src.data.generate_synthetic import SyntheticConfig, generate_synthetic_dataframe


st.set_page_config(page_title="MMM", layout="wide")

# Minimal styling to elevate UI
st.markdown(
    """
    <style>
    /* Global tweaks */
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    h1, h2, h3 {font-family: Inter, Segoe UI, Roboto, sans-serif;}
    .metric-container {background: #f6f8fa; border: 1px solid #e5e7eb; border-radius: 10px; padding: 14px;}
    .section-card {background: #ffffff; border: 1px solid #e5e7eb; border-radius: 12px; padding: 16px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("## Marketing Mix Modeling")

cfg = load_config()
channels_cfg = cfg["channels"]

# App state defaults
if "data_source" not in st.session_state:
    st.session_state["data_source"] = "Use sample data"
if "sample_years" not in st.session_state:
    st.session_state["sample_years"] = 3
if "train_weeks" not in st.session_state:
    st.session_state["train_weeks"] = int(cfg["splits"]["train_weeks"])
if "test_weeks" not in st.session_state:
    st.session_state["test_weeks"] = int(cfg["splits"]["test_weeks"]) 
if "df" not in st.session_state:
    st.session_state["df"] = None



def load_excel(file) -> pd.DataFrame:
    df = pd.read_excel(file)
    # Try to parse week column
    if "week" in df.columns:
        df["week"] = pd.to_datetime(df["week"])  # expects weekly timestamps
    else:
        st.error("Excel must contain a 'week' column (dates)")
        st.stop()
    return df


def ensure_channel_columns(df: pd.DataFrame, channels: List[Dict]) -> List[str]:
    present = []
    for ch in channels:
        col = f"spend_{ch['name']}"
        if col in df.columns:
            present.append(ch['name'])
    return present


def run_mmm(df: pd.DataFrame, channels: List[Dict], train_weeks: int, test_weeks: int):
    df_fe = apply_channel_transforms(df, channels)
    df_fe = df_fe.set_index("week").sort_index()
    assert train_weeks + test_weeks <= len(df_fe), "Train+test exceeds data length"

    train_df = df_fe.iloc[:train_weeks]
    test_df = df_fe.iloc[train_weeks: train_weeks + test_weeks]

    X_train, y_train, feature_cols = build_feature_matrix(train_df, channels)
    X_test = test_df[feature_cols]
    y_test = test_df["sales"]

    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)

    res = fit_ridge_mmm(
        X_train=X_train_s,
        y_train=y_train,
        X_test=X_test_s,
        y_test=y_test,
        alpha_grid=[float(a) for a in cfg["model"]["alpha_grid"]],
        n_splits=int(cfg["model"]["time_series_cv_folds"]),
    )

    contrib_train = decompose_contributions(X_train_s, res.coefs, res.intercept)
    contrib_test = decompose_contributions(X_test_s, res.coefs, res.intercept)
    channel_summary = summarize_channel_contributions(pd.concat([contrib_train, contrib_test]))
    baseline_pred_test = pd.Series(res.pred_test, index=test_df.index, name="pred_sales")
    return res, channel_summary, scaler, feature_cols, train_df, test_df, df, baseline_pred_test


def recommend_allocation(channel_summary: pd.Series, channels: List[Dict]) -> pd.DataFrame:
    # Build params and coefficients maps
    params = [
        ChannelTransformParams(
            name=ch["name"],
            adstock_alpha=float(ch.get("adstock_alpha", 0.5)),
            saturation_alpha=float(ch.get("saturation_alpha", 1.0)),
            saturation_gamma=float(ch.get("saturation_gamma", 1.0)),
        )
        for ch in channels
    ]
    # Use learned coefficients from standardized features: map from feature coefs
    # Here we approximate by using total contributions as a proxy for effectiveness
    coef_map = {}
    for ch in [c["name"] for c in channels]:
        coef_map[f"{ch}_sat"] = float(channel_summary.get(ch, 0.0))

    budget_cfg = cfg["optimization"]
    alloc = optimize_budget(
        total_budget=float(budget_cfg["total_budget"]),
        channel_params=params,
        coefficients=coef_map,
        min_share=float(budget_cfg["min_channel_share"]),
        max_share=float(budget_cfg["max_channel_share"]),
    )
    return pd.DataFrame([alloc]).T.rename(columns={0: "recommended_budget"}).sort_values("recommended_budget", ascending=False)


def generate_sample_dataframe(years: int) -> pd.DataFrame:
    periods = int(52 * years)
    time_cfg = cfg["time"]
    synth_cfg = SyntheticConfig(
        start_date=time_cfg["start_date"],
        periods=periods,
        freq=time_cfg["freq"],
        channels=channels_cfg,
        include_price_discount=bool(cfg["controls"].get("include_price_discount", True)),
        include_distribution=bool(cfg["controls"].get("include_distribution", True)),
        include_competitor_activity=bool(cfg["controls"].get("include_competitor_activity", True)),
        random_seed=int(cfg["project"].get("random_seed", 42)),
    )
    df = generate_synthetic_dataframe(synth_cfg)
    return df


def download_excel_button(df: pd.DataFrame, label: str, filename: str):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False)
    st.download_button(label=label, data=buf.getvalue(), file_name=filename, mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


df: pd.DataFrame | None = st.session_state.get("df")

tabs = st.tabs([
    "Overview",
    "Data",
    "Modeling",
    "What‑if",
    "Optimization",
])

with tabs[0]:
    st.markdown("#### Overview")
    st.write("Professional MMM dashboard. Currently you can display demo data or try with your own.")

    with st.form("controls_form", clear_on_submit=False):
        col_a, col_b = st.columns(2)
        with col_a:
            data_source = st.radio("Data source", ["Use sample data", "Upload Excel"], index=0 if st.session_state["data_source"]=="Use sample data" else 1)
            uploaded = None
            if data_source == "Use sample data":
                sample_years = st.slider("Sample years (weekly)", 3, 4, int(st.session_state["sample_years"]))
            else:
                uploaded = st.file_uploader("Upload Excel (xlsx)", type=["xlsx"])
                st.caption("Required columns: week, sales; spend columns (e.g., spend_tv, spend_digital, ...); optional: price_discount, distribution, competitor_index.")
        with col_b:
            train_weeks = st.number_input("Train weeks", min_value=52, max_value=260, value=int(st.session_state["train_weeks"]))
            test_weeks = st.number_input("Test weeks", min_value=4, max_value=104, value=int(st.session_state["test_weeks"]))
        submitted = st.form_submit_button("Apply settings")

    if submitted:
        st.session_state["data_source"] = data_source
        st.session_state["train_weeks"] = int(train_weeks)
        st.session_state["test_weeks"] = int(test_weeks)
        if data_source == "Use sample data":
            st.session_state["sample_years"] = int(sample_years)
            st.session_state["df"] = generate_sample_dataframe(int(sample_years))
        else:
            if uploaded is not None:
                st.session_state["df"] = load_excel(uploaded)
    df = st.session_state.get("df")
    if df is not None:
        kpi1, kpi2, kpi3 = st.columns(3)
        with kpi1:
            st.markdown("Sales rows")
            st.markdown(f"<div class='metric-container'><h3>{len(df):,}</h3></div>", unsafe_allow_html=True)
        with kpi2:
            st.markdown("Time span (weeks)")
            st.markdown(f"<div class='metric-container'><h3>{df['week'].nunique():,}</h3></div>", unsafe_allow_html=True)
        with kpi3:
            channels_present = [c for c in channels_cfg if f"spend_{c['name']}" in df.columns]
            st.markdown("Channels detected")
            st.markdown(f"<div class='metric-container'><h3>{len(channels_present)}</h3></div>", unsafe_allow_html=True)
    else:
        st.info("No data yet. Use the controls above to load demo data or your Excel.")

    with st.expander("Data requirements (last ~3 years, weekly)", expanded=True):
        st.write("Currently displaying demo data when selected. You can also try with your own data. Provide last ~3 years of weekly rows with:")
        st.markdown("- week (date), sales (numeric)\n- spend_tv, spend_digital, spend_search, spend_social, spend_ooh, spend_trade (one or more)\n- Optional: price_discount, distribution, competitor_index")

with tabs[1]:
    st.markdown("#### Data")
    df = st.session_state.get("df")
    if df is None:
        st.info("Use the Overview tab controls to upload or generate sample data.")
    else:
        with st.expander("Preview first 10 rows", expanded=True):
            st.dataframe(df.head(10))
            download_excel_button(df, "Download current data as Excel", "current_mmm_data.xlsx")
        used_channels = ensure_channel_columns(df, channels_cfg)
        st.markdown("Detected spend channels: ")
        st.write(used_channels if used_channels else "None found")
        # Quick EDA visuals
        st.markdown("##### Quick EDA")
        c1, c2 = st.columns(2)
        with c1:
            st.line_chart(df.set_index("week")["sales"], height=240)
        with c2:
            spend_cols = [c for c in df.columns if c.startswith("spend_")]
            if spend_cols:
                st.bar_chart(df[spend_cols].mean().sort_values(ascending=False), height=240)
            else:
                st.info("No spend columns to chart.")

with tabs[2]:
    st.markdown("#### Modeling & Attribution")
    df = st.session_state.get("df")
    if df is None:
        st.info("Use the Overview tab to provide data first.")
    else:
        used_channels = ensure_channel_columns(df, channels_cfg)
        if not used_channels:
            st.warning("No spend_* columns detected. Include at least one channel spend column.")
        else:
            filtered_channels = [ch for ch in channels_cfg if ch["name"] in used_channels]
            res, channel_summary, scaler, feature_cols, train_df, test_df, df_orig, baseline_pred_test = run_mmm(
                df,
                filtered_channels,
                train_weeks=int(st.session_state["train_weeks"]),
                test_weeks=int(st.session_state["test_weeks"]),
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Train R²", f"{res.metrics['train_r2']:.3f}")
            m2.metric("Test R²", f"{res.metrics['test_r2']:.3f}")
            m3.metric("Test MAPE", f"{res.metrics['test_mape']:.3f}")
            st.caption(f"Selected alpha (ridge): {res.alpha}")
            st.markdown("##### Channel attributions (train+test total)")
            st.dataframe(channel_summary.rename("total_contribution").to_frame())
            st.divider()
            st.session_state["_model_ctx"] = {
                "res": res,
                "channel_summary": channel_summary,
                "scaler": scaler,
                "feature_cols": feature_cols,
                "train_df": train_df,
                "test_df": test_df,
                "df_orig": df_orig,
                "baseline_pred_test": baseline_pred_test,
                "filtered_channels": filtered_channels,
            }

with tabs[3]:
    st.markdown("#### What‑if analysis (test horizon)")
    ctx = st.session_state.get("_model_ctx")
    if not ctx:
        st.info("Run a model in the Modeling tab first.")
    else:
        filtered_channels = ctx["filtered_channels"]
        res = ctx["res"]
        scaler = ctx["scaler"]
        feature_cols = ctx["feature_cols"]
        test_df = ctx["test_df"]
        df_orig = ctx["df_orig"]
        baseline_pred_test = ctx["baseline_pred_test"]

        with st.form("whatif_form", clear_on_submit=False):
            ch_name = st.selectbox("Channel", options=[ch["name"] for ch in filtered_channels])
            pct_increase = st.slider("Increase spend by (%)", 0, 200, 20, 5)
            submitted = st.form_submit_button("Run scenario")

        if submitted:
            factor = 1.0 + pct_increase / 100.0
            df_scn = df_orig.copy()
            spend_col = f"spend_{ch_name}"
            test_idx = test_df.index
            df_scn = df_scn.set_index("week").sort_index()
            if spend_col in df_scn.columns:
                df_scn.loc[test_idx, spend_col] = df_scn.loc[test_idx, spend_col] * factor
            df_scn = df_scn.reset_index()

            df_scn_fe = apply_channel_transforms(df_scn, filtered_channels).set_index("week").sort_index()
            X_scn = df_scn_fe.loc[test_idx, feature_cols]
            X_scn_s = pd.DataFrame(scaler.transform(X_scn), index=X_scn.index, columns=X_scn.columns)
            yhat_scn = res.model.predict(X_scn_s)

            base_total = float(baseline_pred_test.loc[test_idx].sum())
            scn_total = float(pd.Series(yhat_scn, index=test_idx).sum())
            incr_sales = scn_total - base_total

            base_spend = float(df_orig.set_index("week").loc[test_idx, spend_col].sum())
            scn_spend = float(df_scn.set_index("week").loc[test_idx, spend_col].sum())
            incr_spend = scn_spend - base_spend
            roi = (incr_sales / incr_spend) if incr_spend > 0 else np.nan

            k1, k2, k3 = st.columns(3)
            k1.metric("Incremental sales", f"{incr_sales:,.0f}")
            k2.metric("Incremental spend", f"{incr_spend:,.0f}")
            k3.metric("ROI (sales per $)", f"{roi:,.3f}")

with tabs[4]:
    st.markdown("#### Budget Optimization")
    ctx = st.session_state.get("_model_ctx")
    if not ctx:
        st.info("Run a model in the Modeling tab first.")
    else:
        channel_summary = ctx["channel_summary"]
        filtered_channels = ctx["filtered_channels"]
        with st.form("opt_form"):
            total_budget = st.number_input("Total budget ($)", min_value=100_000, max_value=100_000_000, value=int(cfg["optimization"]["total_budget"]))
            min_share = st.slider("Min channel share", 0.0, 0.5, float(cfg["optimization"]["min_channel_share"]), 0.01)
            max_share = st.slider("Max channel share", 0.1, 1.0, float(cfg["optimization"]["max_channel_share"]), 0.01)
            submitted = st.form_submit_button("Recommend allocation")
        if submitted:
            params = [
                ChannelTransformParams(
                    name=ch["name"],
                    adstock_alpha=float(ch.get("adstock_alpha", 0.5)),
                    saturation_alpha=float(ch.get("saturation_alpha", 1.0)),
                    saturation_gamma=float(ch.get("saturation_gamma", 1.0)),
                )
                for ch in filtered_channels
            ]
            coef_map = {f"{ch['name']}_sat": float(channel_summary.get(ch["name"], 0.0)) for ch in filtered_channels}
            alloc = optimize_budget(
                total_budget=float(total_budget),
                channel_params=params,
                coefficients=coef_map,
                min_share=float(min_share),
                max_share=float(max_share),
            )
            out_df = pd.DataFrame([alloc]).T.rename(columns={0: "recommended_budget"}).sort_values("recommended_budget", ascending=False)
            st.dataframe(out_df)

