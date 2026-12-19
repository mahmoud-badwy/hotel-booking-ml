"""End-to-End Streamlit GUI for CSE382 Hotel Booking Demand (City Hotel H2)."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.artifacts.loader import list_artifacts, load_artifact
from src.classification.predict import predict as predict_cancel
from src.data.loader import load_clean_data, load_raw
from src.regression.pipeline import predict_adr
from src.utils.config import load_config, load_tuning_config, resolve

st.set_page_config(
    page_title="City Hotel (H2) ML System — CSE382",
    page_icon="🏨",
    layout="wide",
)

BOOKING_PRESETS = {
    "Summer Online TA (2 Adults, BB)": {
        "LeadTime": 30, "ArrivalDateYear": 2017, "ArrivalDateMonth": "July",
        "ArrivalDateDayOfMonth": 15, "StaysInWeekendNights": 1, "StaysInWeekNights": 2,
        "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB", "Country": "PRT",
        "MarketSegment": "Online TA", "DistributionChannel": "TA/TO",
        "IsRepeatedGuest": 0, "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0,
        "ReservedRoomType": "A", "DepositType": "No Deposit", "Agent": "9",
        "Company": "", "CustomerType": "Transient",
    },
    "Non-Refundable Group (High Cancel Risk)": {
        "LeadTime": 180, "ArrivalDateYear": 2016, "ArrivalDateMonth": "August",
        "ArrivalDateDayOfMonth": 12, "StaysInWeekendNights": 2, "StaysInWeekNights": 3,
        "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB", "Country": "PRT",
        "MarketSegment": "Groups", "DistributionChannel": "TA/TO",
        "IsRepeatedGuest": 0, "PreviousCancellations": 1, "PreviousBookingsNotCanceled": 0,
        "ReservedRoomType": "A", "DepositType": "Non Refund", "Agent": "1",
        "Company": "", "CustomerType": "Transient-Party",
    },
    "Corporate Weekday Repeated Guest": {
        "LeadTime": 5, "ArrivalDateYear": 2017, "ArrivalDateMonth": "March",
        "ArrivalDateDayOfMonth": 8, "StaysInWeekendNights": 0, "StaysInWeekNights": 2,
        "Adults": 1, "Children": 0, "Babies": 0, "Meal": "BB", "Country": "PRT",
        "MarketSegment": "Corporate", "DistributionChannel": "Corporate",
        "IsRepeatedGuest": 1, "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 3,
        "ReservedRoomType": "D", "DepositType": "No Deposit", "Agent": "",
        "Company": "40", "CustomerType": "Transient",
    },
}


@st.cache_data(show_spinner=False)
def get_dataset_summary():
    cfg = load_config()
    raw_df = load_raw(cfg)
    clean_df = load_clean_data(cfg)
    missing_raw = raw_df.isna().sum()
    missing_df = (
        missing_raw[missing_raw > 0]
        .rename("Missing Count")
        .to_frame()
        .assign(**{"Missing %": lambda d: (d["Missing Count"] / len(raw_df) * 100).round(2)})
    )
    return {
        "raw_rows": len(raw_df),
        "raw_cols": raw_df.shape[1],
        "duplicates": int(raw_df.duplicated().sum()),
        "clean_rows": len(clean_df),
        "cancel_rate": float(clean_df["IsCanceled"].mean()),
        "adr_median": float(clean_df["ADR"].median()),
        "adr_mean": float(clean_df["ADR"].mean()),
        "sample": clean_df.head(20),
        "describe": clean_df.describe().T.round(2),
        "missing_df": missing_df,
    }


def _read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def _read_json_if_exists(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _show_image_if_exists(path: Path, caption: str):
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


def main():
    cfg = load_config()
    out_root = resolve(cfg["paths"]["outputs_dir"])

    st.title("🏨 City Hotel (H2) — End-to-End Machine Learning System")
    st.caption(
        "CSE382 Project • Regression (ADR), Classification (IsCanceled), "
        "Dimensionality Reduction (PCA/LDA), and Unsupervised Clustering"
    )

    page = st.sidebar.radio(
        "Navigation",
        [
            "1. Dataset & EDA",
            "2. Regression (ADR)",
            "3. Classification (IsCanceled)",
            "4. Clustering",
            "5. Live Booking Predictor",
            "6. Train & Saved Artifacts",
        ],
    )

    # ------------------------------------------------------------------
    # 1. Dataset & EDA
    # ------------------------------------------------------------------
    if page == "1. Dataset & EDA":
        st.header("Dataset Overview & Exploratory Data Analysis (H2.csv)")
        summary = get_dataset_summary()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Bookings (H2)", f"{summary['raw_rows']:,}")
        c2.metric("Exact Duplicates", f"{summary['duplicates']:,}")
        c3.metric("Deduplicated Rows", f"{summary['clean_rows']:,}")
        c4.metric("Cancellation Rate", f"{summary['cancel_rate']*100:.1f}%")

        tab_data, tab_plots, tab_leak = st.tabs(["Data & Summary Stats", "EDA Visualizations", "Leakage Audit"])

        with tab_data:
            st.subheader("Task Cleaning & Data Scope Summary (All 3 Tasks)")
            t1, t2, t3 = st.columns(3)
            reg_clean = _read_json_if_exists(out_root / "regression" / "cleaning_report.json")
            cls_clean = _read_json_if_exists(out_root / "classification" / "cleaning_report.json")
            clu_qual = _read_json_if_exists(out_root / "clustering" / "data_quality.json")
            with t1:
                st.markdown("**Task A — Regression (ADR)**")
                if reg_clean:
                    st.write(f"Dev rows: `{reg_clean.get('rows_before')}` → `{reg_clean.get('rows_after')}` (dropped ADR ≤ 0 or > 1000)")
            with t2:
                st.markdown("**Task B — Classification (IsCanceled)**")
                if cls_clean:
                    st.write(f"Dev rows: `{cls_clean.get('rows_before')}` → `{cls_clean.get('rows_after')}`")
            with t3:
                st.markdown("**Task C — Clustering (Unsupervised)**")
                if clu_qual:
                    st.write(f"Full cohort rows: `{clu_qual.get('source_rows', clu_qual.get('rows', 'N/A'))}`")

            col_a, col_b = st.columns([1, 2])
            with col_a:
                st.subheader("Missing Values (Raw H2)")
                if summary["missing_df"].empty:
                    st.write("No missing values.")
                else:
                    st.dataframe(summary["missing_df"], width="stretch")
            with col_b:
                st.subheader("Numeric Summary Statistics")
                st.dataframe(summary["describe"], width="stretch")

            st.subheader("Sample Cleaned Records")
            st.dataframe(summary["sample"], width="stretch")

        with tab_plots:
            reg_out = out_root / "regression"
            cls_eda = out_root / "classification" / "eda"
            clu_out = out_root / "clustering"
            col1, col2 = st.columns(2)
            with col1:
                _show_image_if_exists(reg_out / "adr_distribution.png", "Task A: ADR Distribution (Raw vs log1p)")
                _show_image_if_exists(reg_out / "adr_by_ReservedRoomType.png", "Task A: ADR by Reserved Room Type")
                _show_image_if_exists(cls_eda / "target_distribution.png", "Task B: Cancellation Target Distribution")
                _show_image_if_exists(clu_out / "feature_distributions.png", "Task C: Clustering Feature Distributions")
            with col2:
                _show_image_if_exists(reg_out / "adr_by_ArrivalDateMonth.png", "Task A: ADR by Arrival Month")
                _show_image_if_exists(reg_out / "adr_by_MarketSegment.png", "Task A: ADR by Market Segment")
                _show_image_if_exists(cls_eda / "numeric_distributions.png", "Task B: Numeric Feature Distributions")

        with tab_leak:
            st.subheader("Leakage Audit Summary (All 3 Tasks)")
            st.markdown(
                """
                * **Task A (Regression — ADR):** Prediction at booking entry. Post-booking/outcome fields (`ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `RequiredCarParkingSpaces`, `IsCanceled`) are blocked.
                * **Task B (Classification — IsCanceled):** Prediction at booking entry. Outcome, lifecycle, and target-leaking fields (`ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `ADR`, `DaysInWaitingList`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`, `ArrivalDateYear`) are blocked.
                * **Task C (Clustering):** Genuinely unsupervised — `IsCanceled`, `ADR`, and lifecycle outcome columns are excluded from clustering features and parameter selection.
                * **Split & Preprocessing Isolation:** All imputers, scalers, encoders, PCA/LDA, and hyperparameter searches are fit strictly inside training folds on the `dev` split; the `test` split is locked.
                """
            )
            for label, fname in [
                ("Task A Leakage Audit (docs/leakage_audit.md)", "leakage_audit.md"),
                ("Task B Leakage Audit (docs/Leakage.md)", "Leakage.md"),
                ("Project Audit Notes (docs/Audit.md)", "Audit.md"),
            ]:
                doc_path = PROJECT_ROOT / "docs" / fname
                if doc_path.exists():
                    with st.expander(label):
                        st.markdown(doc_path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # 2. Regression (ADR)
    # ------------------------------------------------------------------
    elif page == "2. Regression (ADR)":
        st.header("Task A — Average Daily Rate (ADR) Regression")
        reg_out = out_root / "regression"

        final_df = _read_csv_if_exists(reg_out / "final_test_results.csv")
        if final_df is not None:
            row = final_df.iloc[0]
            st.success(
                f"**Selected Final Model:** `{row['selected_model']}` ({row['config']}) • "
                f"Test MAE: **{row['test_mae']:.3f} EUR/night** • "
                f"Test RMSE: **{row['test_rmse']:.3f}** • Test R²: **{row['test_r2']:.4f}**"
            )

        tab_comp, tab_tune, tab_pca, tab_diag = st.tabs(
            ["Model Comparison", "Hyperparameter Tuning", "PCA Experiment", "Final Test Diagnostics"]
        )

        with tab_comp:
            all_df = _read_csv_if_exists(reg_out / "all_results.csv")
            if all_df is not None:
                st.dataframe(all_df.sort_values("cv_mae_mean", ascending=True), width="stretch")
            _show_image_if_exists(reg_out / "model_comparison.png", "5-Fold CV MAE Comparison")

        with tab_tune:
            tuned_df = _read_csv_if_exists(reg_out / "tuned_results.csv")
            if tuned_df is not None:
                st.subheader("Tuned Model Results (5-Fold CV on Dev)")
                st.dataframe(tuned_df, width="stretch")
            tune_cfg = load_tuning_config()
            with st.expander("Configured Search Spaces (configs/tuning.yaml)"):
                st.json(tune_cfg.get("regression", {}))

        with tab_pca:
            pca_df = _read_csv_if_exists(reg_out / "pca_results.csv")
            if pca_df is not None:
                st.dataframe(pca_df, width="stretch")
            var_summary = _read_json_if_exists(reg_out / "pca_variance_summary.json")
            if var_summary:
                st.json(var_summary)
            _show_image_if_exists(reg_out / "pca_explained_variance.png", "PCA Cumulative Explained Variance")

        with tab_diag:
            if final_df is not None:
                st.dataframe(final_df, width="stretch")
            c1, c2 = st.columns(2)
            with c1:
                _show_image_if_exists(reg_out / "pred_vs_actual_final.png", "Predicted vs Actual ADR (Test Set)")
            with c2:
                _show_image_if_exists(reg_out / "residuals_final.png", "Residuals Analysis (Test Set)")

    # ------------------------------------------------------------------
    # 3. Classification (IsCanceled)
    # ------------------------------------------------------------------
    elif page == "3. Classification (IsCanceled)":
        st.header("Task B — Booking Cancellation Classification (IsCanceled)")
        cls_out = out_root / "classification"

        sel = _read_json_if_exists(cls_out / "selected_model.json")
        if sel:
            st.success(
                f"**Selected Final Model:** `{sel['artifact']}` ({sel['criterion']}) • "
                f"CV F1: **{sel['cv_f1']:.4f}** • CV ROC-AUC: **{sel['cv_roc_auc']:.4f}**"
            )

        tab_comp, tab_tune, tab_pca_lda, tab_cm = st.tabs(
            ["CV & Test Comparison", "Hyperparameter Tuning (Optuna)", "PCA & LDA Experiment", "Confusion Matrices"]
        )

        with tab_comp:
            cv_df = _read_csv_if_exists(cls_out / "comparison_cv.csv")
            if cv_df is not None:
                st.subheader("5-Fold CV Comparison (Dev Set)")
                st.dataframe(cv_df, width="stretch")
            test_df = _read_csv_if_exists(cls_out / "comparison_test.csv")
            if test_df is not None:
                st.subheader("Final Held-Out Test Comparison")
                st.dataframe(test_df, width="stretch")
            _show_image_if_exists(cls_out / "roc_comparison.png", "ROC Curve Comparison (Test Set)")

        with tab_tune:
            for model_name in ["logistic", "random_forest", "decision_tree"]:
                best_p = _read_json_if_exists(cls_out / f"{model_name}_best_params.json")
                if best_p:
                    with st.expander(f"{model_name} — Best Hyperparameters & Trials"):
                        st.json(best_p)
                        trials_df = _read_csv_if_exists(cls_out / f"{model_name}_tuning_trials.csv")
                        if trials_df is not None:
                            st.dataframe(trials_df, width="stretch")

        with tab_pca_lda:
            pca_lda_df = _read_csv_if_exists(cls_out / "pca_lda_cv.csv")
            if pca_lda_df is not None:
                st.subheader("Original vs PCA vs LDA Comparison (5-Fold CV)")
                st.dataframe(pca_lda_df, width="stretch")
            _show_image_if_exists(cls_out / "pca_variance.png", "PCA Cumulative Explained Variance (Classification)")

        with tab_cm:
            for model_name in ["logistic", "random_forest", "decision_tree"]:
                st.subheader(model_name.replace("_", " ").title())
                c1, c2 = st.columns(2)
                with c1:
                    _show_image_if_exists(
                        cls_out / f"{model_name}_baseline_confusion.png",
                        f"{model_name} (Baseline)",
                    )
                with c2:
                    _show_image_if_exists(
                        cls_out / f"{model_name}_tuned_confusion.png",
                        f"{model_name} (Tuned)",
                    )

    # ------------------------------------------------------------------
    # 4. Clustering
    # ------------------------------------------------------------------
    elif page == "4. Clustering":
        st.header("Task C — Unsupervised Booking Segmentation")
        clu_out = out_root / "clustering"
        algorithm = st.selectbox(
            "Inspect clustering algorithm",
            ["kmeans", "agglomerative", "gmm", "dbscan"],
            format_func=lambda name: {
                "kmeans": "K-Means", "agglomerative": "Agglomerative",
                "gmm": "Gaussian Mixture", "dbscan": "DBSCAN",
            }[name],
        )
        stage = st.selectbox("Model stage", ["baseline", "tuned"], index=1)
        model_out = clu_out / algorithm / stage if stage == "baseline" else clu_out / algorithm
        if algorithm == "agglomerative":
            st.caption("Agglomerative was fitted and profiled on the 2,000-booking search sample.")
        else:
            st.caption("This model was fitted and profiled on all 79,330 bookings.")
        if algorithm == "dbscan" and stage == "baseline":
            st.warning("DBSCAN baseline uses the untuned parameters and creates many small clusters; inspect the comparison metrics before interpreting its groups.")

        sel = _read_json_if_exists(clu_out / "selected_model.json")
        if sel:
            st.success(
                f"**Selected Clustering Model:** `{sel['algorithm']}` ({sel['stage']}) • "
                f"Parameters: `{sel['parameters']}`"
            )

        tab_comp, tab_vis, tab_prof = st.tabs(
            ["Algorithm Comparison & Search", "Visualizations & Dendrogram", "Cluster Profiles & Report"]
        )

        with tab_comp:
            comp_df = _read_csv_if_exists(clu_out / "comparison.csv")
            if comp_df is not None:
                st.subheader("Baseline vs Tuned Clustering Algorithms")
                st.dataframe(comp_df, width="stretch")
                st.subheader("Selected Model Results")
                st.dataframe(comp_df[(comp_df["algorithm"] == algorithm)
                                     & (comp_df["stage"] == stage)], width="stretch")
            search_df = _read_csv_if_exists(clu_out / "search_results.csv")
            if search_df is not None:
                st.subheader("Parameter Search Results")
                st.dataframe(search_df, width="stretch")
            _show_image_if_exists(clu_out / "search_silhouette.png", "Silhouette Score Across Parameter Search")

        with tab_vis:
            c1, c2 = st.columns(2)
            with c1:
                _show_image_if_exists(model_out / "clusters_pca.png", f"{algorithm} 2D PCA Cluster Projection")
                _show_image_if_exists(model_out / "cluster_sizes.png", f"{algorithm} {stage} Cluster Sizes")
            with c2:
                _show_image_if_exists(clu_out / "hierarchical_dendrogram.png", "Agglomerative Hierarchical Dendrogram")
                _show_image_if_exists(clu_out / "pca_explained_variance.png", "PCA Explained Variance (Clustering)")

        with tab_prof:
            prof_df = _read_csv_if_exists(model_out / "cluster_profiles.csv")
            if prof_df is not None:
                st.subheader(f"{algorithm} {stage} Cluster Profiles")
                st.dataframe(prof_df, width="stretch")
            else:
                st.info("Run the clustering training pipeline to generate this model's profiles.")
            num_prof = _read_csv_if_exists(model_out / "cluster_numeric_profiles.csv")
            if num_prof is not None:
                st.subheader("Numeric Profiles")
                st.dataframe(num_prof, width="stretch")
            cat_prof = _read_csv_if_exists(model_out / "cluster_categorical_profiles.csv")
            if cat_prof is not None:
                st.subheader("Categorical Profiles")
                st.dataframe(cat_prof, width="stretch")
            report_md = clu_out / "CLUSTERING_REPORT.md"
            if report_md.exists():
                with st.expander("Clustering Report & Interpretation (CLUSTERING_REPORT.md)", expanded=True):
                    st.markdown(report_md.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # 5. Live Booking Predictor
    # ------------------------------------------------------------------
    elif page == "5. Live Booking Predictor":
        st.header("Live Booking Inference (Loaded from Saved Artifacts)")

        pred_mode = st.radio(
            "Select Task to Predict",
            [
                "Regression (ADR)",
                "Classification (IsCanceled)",
                "Clustering (Customer Segment)",
            ],
            horizontal=True,
        )

        preset_name = st.selectbox("Load Booking Preset", list(BOOKING_PRESETS.keys()))
        defaults = BOOKING_PRESETS[preset_name]

        reg_artifacts = list_artifacts("regression", cfg=cfg)
        cls_artifacts = list_artifacts("classification", cfg=cfg)
        clu_artifacts = [
            a for a in list_artifacts("clustering", cfg=cfg)
            if a.startswith(("kmeans_", "gmm_"))
            or a in (
                "agglomerative_baseline_assigner",
                "agglomerative_tuned_assigner",
                "dbscan_baseline_assigner",
                "dbscan_tuned_assigner",
            )
        ]

        use_reg = pred_mode == "Regression (ADR)"
        use_cls = pred_mode == "Classification (IsCanceled)"
        use_clu = pred_mode == "Clustering (Customer Segment)"

        selected_reg = selected_cls = selected_clu = None
        if use_reg:
            if reg_artifacts:
                reg_idx = reg_artifacts.index("final_model") if "final_model" in reg_artifacts else 0
                selected_reg = st.selectbox("Regression Artifact (ADR)", reg_artifacts, index=reg_idx)
            else:
                st.warning("No regression artifacts found locally.")
        elif use_cls:
            if cls_artifacts:
                cls_idx = cls_artifacts.index("selected_model") if "selected_model" in cls_artifacts else 0
                selected_cls = st.selectbox("Classification Artifact (IsCanceled)", cls_artifacts, index=cls_idx)
            else:
                st.warning("No classification artifacts found locally.")
        elif use_clu:
            if clu_artifacts:
                clu_idx = clu_artifacts.index("kmeans_tuned") if "kmeans_tuned" in clu_artifacts else 0
                selected_clu = st.selectbox("Clustering Artifact (Segment)", clu_artifacts, index=clu_idx)
            else:
                st.warning("No clustering artifacts found locally.")

        months = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ]
        meals = ["BB", "HB", "FB", "SC", "Undefined"]
        segments = ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary", "Aviation"]
        channels = ["TA/TO", "Direct", "Corporate", "GDS"]
        rooms = ["A", "B", "C", "D", "E", "F", "G"]
        deposits = ["No Deposit", "Non Refund", "Refundable"]
        cust_types = ["Transient", "Transient-Party", "Contract", "Group"]

        with st.form("booking_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                lead_time = st.number_input("Lead Time (days)", min_value=0, max_value=750, value=int(defaults["LeadTime"]))
                arrival_year = st.selectbox("Arrival Year", [2015, 2016, 2017], index=[2015, 2016, 2017].index(defaults["ArrivalDateYear"]))
                arrival_month = st.selectbox("Arrival Month", months, index=months.index(defaults["ArrivalDateMonth"]))
                arrival_day = st.number_input("Arrival Day", min_value=1, max_value=31, value=int(defaults["ArrivalDateDayOfMonth"]))
                weekend_nights = st.number_input("Weekend Nights", min_value=0, max_value=20, value=int(defaults["StaysInWeekendNights"]))
                week_nights = st.number_input("Week Nights", min_value=0, max_value=40, value=int(defaults["StaysInWeekNights"]))
                adults = st.number_input("Adults", min_value=1, max_value=10, value=int(defaults["Adults"]))

            with c2:
                children = st.number_input("Children", min_value=0, max_value=10, value=int(defaults["Children"]))
                babies = st.number_input("Babies", min_value=0, max_value=10, value=int(defaults["Babies"]))
                meal = st.selectbox("Meal Plan", meals, index=meals.index(defaults["Meal"]))
                country = st.text_input("Country Code (ISO-3)", value=defaults["Country"])
                market_segment = st.selectbox("Market Segment", segments, index=segments.index(defaults["MarketSegment"]))
                dist_channel = st.selectbox("Distribution Channel", channels, index=channels.index(defaults["DistributionChannel"]))
                room_type = st.selectbox("Reserved Room Type", rooms, index=rooms.index(defaults["ReservedRoomType"]))

            with c3:
                deposit_type = st.selectbox("Deposit Type", deposits, index=deposits.index(defaults["DepositType"]))
                customer_type = st.selectbox("Customer Type", cust_types, index=cust_types.index(defaults["CustomerType"]))
                is_repeated = st.selectbox("Repeated Guest", [0, 1], index=int(defaults["IsRepeatedGuest"]))
                prev_cancel = st.number_input("Previous Cancellations", min_value=0, max_value=30, value=int(defaults["PreviousCancellations"]))
                prev_not_cancel = st.number_input("Previous Not Canceled", min_value=0, max_value=100, value=int(defaults["PreviousBookingsNotCanceled"]))
                agent = st.text_input("Agent ID (or leave empty)", value=defaults["Agent"])
                company = st.text_input("Company ID (or leave empty)", value=defaults["Company"])

            submitted = st.form_submit_button("Run Prediction", type="primary")

        if submitted:
            payload = {
                "LeadTime": lead_time,
                "ArrivalDateYear": arrival_year,
                "ArrivalDateMonth": arrival_month,
                "ArrivalDateDayOfMonth": arrival_day,
                "StaysInWeekendNights": weekend_nights,
                "StaysInWeekNights": week_nights,
                "Adults": adults,
                "Children": children,
                "Babies": babies,
                "Meal": meal,
                "Country": country.strip() or "Unknown",
                "MarketSegment": market_segment,
                "DistributionChannel": dist_channel,
                "IsRepeatedGuest": is_repeated,
                "PreviousCancellations": prev_cancel,
                "PreviousBookingsNotCanceled": prev_not_cancel,
                "ReservedRoomType": room_type,
                "DepositType": deposit_type,
                "Agent": agent.strip() or None,
                "Company": company.strip() or None,
                "CustomerType": customer_type,
            }

            if selected_reg:
                preds, _ = predict_adr(payload, model_name=selected_reg, cfg=cfg)
                st.metric("Predicted Average Daily Rate (ADR)", f"{preds[0]:.2f} EUR / night")
                st.caption(f"Regression artifact: `{selected_reg}.joblib`")

            if selected_cls:
                from datetime import datetime
                from src.classification.predict import FORBIDDEN_INPUTS
                dt = datetime.strptime(f"{arrival_year}-{arrival_month}-{arrival_day}", "%Y-%B-%d")
                cls_payload = {k: v for k, v in payload.items() if k not in FORBIDDEN_INPUTS}
                cls_payload["ArrivalDateWeekNumber"] = int(dt.isocalendar().week)
                cls_res = predict_cancel(cls_payload, model_name=selected_cls, cfg=cfg)
                label = "Canceled (1)" if cls_res["IsCanceled"] == 1 else "Not Canceled (0)"
                prob = cls_res["cancellation_probability"] * 100
                st.metric("Predicted Cancellation", label, delta=f"{prob:.1f}% probability", delta_color="inverse")
                st.caption(f"Classification artifact: `{selected_cls}.joblib`")

            if selected_clu:
                from src.clustering.data import INPUT_COLUMNS as CLU_INPUTS
                clu_pipe, _ = load_artifact("clustering", selected_clu, cfg=cfg)
                clu_df = pd.DataFrame([{k: payload[k] for k in CLU_INPUTS}])
                cluster_id = int(clu_pipe.predict(clu_df)[0])
                cluster_name = "Noise / unassigned" if cluster_id == -1 else f"Cluster {cluster_id}"
                st.metric("Assigned Customer Segment", cluster_name)
                st.caption(f"Clustering artifact: `{selected_clu}.joblib`")
                if selected_clu.startswith("agglomerative_") and selected_clu.endswith("_assigner"):
                    st.caption("Approximate assignment: label of the nearest booking in the 2,000-row fitted sample. Agglomerative clustering has no native predict method.")
                elif selected_clu.startswith("dbscan_") and selected_clu.endswith("_assigner"):
                    st.caption("Out-of-sample assignment: nearest fitted DBSCAN core booking within eps; otherwise noise. This does not refit DBSCAN.")
                clu_out = out_root / "clustering"
                algorithm, stage = selected_clu.split("_")[:2]
                model_out = clu_out / algorithm / stage if stage == "baseline" else clu_out / algorithm
                prof_df = _read_csv_if_exists(model_out / "cluster_profiles.csv")
                if prof_df is not None and cluster_id in prof_df["cluster"].values:
                    c_row = prof_df[prof_df["cluster"] == cluster_id].iloc[0]
                    st.info(
                        f"**Segment Share:** {c_row['percent']}% • "
                        f"**Median LeadTime:** {c_row['median_LeadTime']:.0f}d • "
                        f"**Median Nights:** {c_row['median_TotalNights']:.0f} • "
                        f"**Top Segment:** {c_row['top_MarketSegment']}"
                    )

    # ------------------------------------------------------------------
    # 6. Train & Saved Artifacts
    # ------------------------------------------------------------------
    elif page == "6. Train & Saved Artifacts":
        st.header("Train Models & Inspect Saved Artifacts")

        st.subheader("Run Pipeline Command")
        cmd_options = {
            "Regression: Train All Baselines": [sys.executable, "main.py", "train", "--task", "regression", "--model", "all"],
            "Regression: Run Final Test Evaluation": [sys.executable, "main.py", "evaluate", "--task", "regression"],
            "Classification: Run Analysis": [sys.executable, "main.py", "classification", "--action", "analyze"],
            "Classification: Train All Models": [sys.executable, "main.py", "train", "--task", "classification", "--model", "all"],
            "Clustering: Run All Experiments": [sys.executable, "main.py", "train", "--task", "clustering", "--model", "all"],
        }
        chosen_cmd = st.selectbox("Select Pipeline Action", list(cmd_options.keys()))
        if st.button("Run Selected Action"):
            with st.spinner(f"Running: {' '.join(cmd_options[chosen_cmd])}"):
                proc = subprocess.run(
                    cmd_options[chosen_cmd],
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                )
            if proc.returncode == 0:
                st.success("Completed successfully.")
            else:
                st.error(f"Exited with code {proc.returncode}")
            st.code(proc.stdout + "\n" + proc.stderr)

        st.subheader("Saved Local Artifacts (`artifacts/`)")
        st.caption("Note: In Regression, only the selected final model (`final_model.joblib`) is evaluated on the locked test set; all other models show 5-fold CV dev metrics.")
        show_raw_json = st.checkbox("Show Raw Metadata (JSON)", value=False)
        clu_comp = _read_csv_if_exists(out_root / "clustering" / "comparison.csv")
        cls_test = _read_csv_if_exists(out_root / "classification" / "comparison_test.csv")

        for task in ["regression", "classification", "clustering"]:
            st.markdown(f"### Task: {task.capitalize()}")
            arts = list_artifacts(task, cfg=cfg)
            if not arts:
                st.write("No `.joblib` artifacts found locally.")
            else:
                from datetime import datetime, timezone
                summary_rows = []
                raw_metas = {}
                art_dir = resolve(cfg["paths"]["artifacts_dir"]) / task
                for name in arts:
                    _, meta = load_artifact(task, name, cfg=cfg)
                    raw_metas[name] = meta
                    cv = meta.get("cv_metrics", {})
                    test_m = meta.get("test_metrics", {})
                    saved_at = meta.get("saved_at")
                    if not saved_at:
                        mtime = (art_dir / f"{name}.joblib").stat().st_mtime
                        saved_at = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
                    row = {
                        "Artifact": f"{name}.joblib",
                        "Model / Algorithm": meta.get("selected_model") or meta.get("model") or name,
                        "Saved At": str(saved_at)[:19].replace("T", " "),
                    }
                    if task == "regression":
                        cv_mae = cv.get("cv_mae_mean", meta.get("cv_mae_mean"))
                        cv_r2 = cv.get("cv_r2_mean", meta.get("cv_r2_mean"))
                        row["CV MAE"] = f"{cv_mae:.3f}" if cv_mae is not None else "—"
                        row["CV R2"] = f"{cv_r2:.4f}" if cv_r2 is not None else "—"
                        row["Test MAE"] = f"{test_m['mae']:.3f}" if "mae" in test_m else "— (CV only)"
                        row["Test R2"] = f"{test_m['r2']:.4f}" if "r2" in test_m else "— (CV only)"
                    elif task == "classification":
                        t_f1 = meta.get("test_f1")
                        t_auc = meta.get("test_roc_auc")
                        if (t_f1 is None or t_auc is None) and cls_test is not None and "artifact" in meta:
                            m_name = meta.get("model")
                            match = cls_test[(cls_test["model"] == m_name) & (cls_test["config"] == "tuned")]
                            if not match.empty:
                                t_f1 = float(match.iloc[0]["test_f1"])
                                t_auc = float(match.iloc[0]["test_roc_auc"])
                        row["CV F1"] = f"{meta['cv_f1']:.4f}" if "cv_f1" in meta else "—"
                        row["CV ROC-AUC"] = f"{meta['cv_roc_auc']:.4f}" if "cv_roc_auc" in meta else "—"
                        row["Test F1"] = f"{t_f1:.4f}" if t_f1 is not None else "—"
                        row["Test ROC-AUC"] = f"{t_auc:.4f}" if t_auc is not None else "—"
                    elif task == "clustering":
                        if clu_comp is not None and "_" in name:
                            alg, stg = name.split("_", 1)
                            stg = stg.removesuffix("_assigner")
                            match = clu_comp[(clu_comp["algorithm"] == alg) & (clu_comp["stage"] == stg)]
                            if not match.empty:
                                r = match.iloc[0]
                                row["Clusters"] = int(r["observed_clusters"])
                                row["Silhouette"] = f"{r['silhouette']:.4f}"
                                row["Davies-Bouldin"] = f"{r['davies_bouldin']:.4f}"
                            else:
                                row["Clusters"] = "—"
                                row["Silhouette"] = "—"
                                row["Davies-Bouldin"] = "—"
                        else:
                            row["Role"] = "Shared preprocessing / PCA helper"
                    summary_rows.append(row)
                st.dataframe(pd.DataFrame(summary_rows).fillna("—"), width="stretch")
                if show_raw_json:
                    for name, meta in raw_metas.items():
                        if meta:
                            with st.expander(f"{name}.meta.json"):
                                st.json(meta)


if __name__ == "__main__":
    main()
