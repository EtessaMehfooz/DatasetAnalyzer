import time
from typing import Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st

from utils.eda import (
    compute_basic_metadata,
    perform_full_eda,
)
from utils.preprocessing import (
    detect_issues,
    apply_preprocessing_from_strategies,
)
from utils.models import (
    train_all_models,
    evaluate_all_models,
)
from utils.visualization import (
    render_eda_tabs,
    render_model_evaluation_tabs,
)
from utils.report_generator import generate_report


st.set_page_config(
    page_title="AutoML Classification System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    if "df" not in st.session_state:
        st.session_state.df = None
    if "target_col" not in st.session_state:
        st.session_state.target_col = None
    if "eda_results" not in st.session_state:
        st.session_state.eda_results = None
    if "issue_strategies" not in st.session_state:
        st.session_state.issue_strategies: Dict[str, Any] = {}
    if "processed_df" not in st.session_state:
        st.session_state.processed_df = None
    if "train_test_data" not in st.session_state:
        st.session_state.train_test_data: Optional[Tuple] = None
    if "model_results" not in st.session_state:
        st.session_state.model_results: Dict[str, Any] = {}
    if "evaluation_results" not in st.session_state:
        st.session_state.evaluation_results: Dict[str, Any] = {}
    if "best_model_name" not in st.session_state:
        st.session_state.best_model_name = None
    if "current_step" not in st.session_state:
        st.session_state.current_step = 1


def sidebar_navigation() -> str:
    with st.sidebar:
        st.title("🤖 AutoML System")
        st.markdown("---")
        page = st.radio(
            "Navigation",
            [
                "Upload Dataset",
                "EDA",
                "Preprocessing",
                "Model Training",
                "Results",
                "Report",
            ],
        )
        st.markdown("---")
        st.info("**Project Info**\nCS-245 Machine Learning\nStreamlit AutoML Application")
    return page


def render_header():
    st.title("🤖 Automated Machine Learning Classification System")
    st.markdown("Upload your dataset and let AI handle the rest!")

    if "current_step" in st.session_state:
        progress = st.session_state.current_step / 6
        st.progress(progress)

        steps = ["Upload", "EDA", "Issues", "Preprocessing", "Training", "Results"]
        current_idx = max(0, min(len(steps) - 1, st.session_state.current_step - 1))
        current = steps[current_idx]
        st.caption(f"Current Step: {current}")


def page_upload():
    st.subheader("📁 Upload Dataset")

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")
            st.stop()

        st.session_state.df = df
        st.success("✅ Dataset uploaded successfully.")

        # Target selection
        target_col = st.selectbox(
            "Select target column (label)",
            options=df.columns,
            index=len(df.columns) - 1 if len(df.columns) > 0 else 0,
        )
        st.session_state.target_col = target_col

        # Basic metadata
        meta = compute_basic_metadata(df)
        st.markdown("### Dataset Overview")
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", meta["rows"])
        col2.metric("Columns", meta["cols"])
        col3.metric("Missing Cells", meta["missing_cells"])

        with st.expander("Column Info"):
            st.dataframe(meta["dtypes"])

        with st.expander("Summary Statistics"):
            st.dataframe(df.describe(include="all").transpose())

        with st.expander("First 5 Rows"):
            st.dataframe(df.head())

        with st.expander("Last 5 Rows"):
            st.dataframe(df.tail())

        # Class distribution
        if target_col:
            st.markdown("### 🎯 Target Class Distribution")
            class_counts = df[target_col].value_counts(dropna=False)
            st.bar_chart(class_counts)

        st.session_state.current_step = max(st.session_state.current_step, 1)


def page_eda():
    if st.session_state.df is None:
        st.warning("Please upload a dataset first on the 'Upload Dataset' page.")
        return
    if st.session_state.target_col is None:
        st.warning("Please select a target column on the 'Upload Dataset' page.")
        return

    st.subheader("🔍 Automated Exploratory Data Analysis")

    if st.button("Run EDA"):
        with st.spinner("Running EDA..."):
            eda_results = perform_full_eda(
                st.session_state.df, st.session_state.target_col
            )
        st.session_state.eda_results = eda_results
        st.success("✅ EDA completed.")
        st.session_state.current_step = max(st.session_state.current_step, 2)

    if st.session_state.eda_results is not None:
        render_eda_tabs(
            st.session_state.df,
            st.session_state.target_col,
            st.session_state.eda_results,
        )
    else:
        st.info("Click **Run EDA** to generate automated analysis.")


def page_preprocessing():
    if st.session_state.df is None:
        st.warning("Please upload a dataset first on the 'Upload Dataset' page.")
        return
    if st.session_state.target_col is None:
        st.warning("Please select a target column on the 'Upload Dataset' page.")
        return

    st.subheader("🧹 Data Issues & Preprocessing")

    df = st.session_state.df.copy()
    target_col = st.session_state.target_col

    # Issue detection based on EDA or direct checks
    issues = detect_issues(df, target_col, st.session_state.eda_results)

    st.markdown("### Detected Issues")
    if not issues:
        st.success("No major issues detected. You can still configure preprocessing.")
    else:
        for issue in issues:
            severity = issue["severity"]
            msg = issue["message"]
            key = issue["key"]
            options = issue["options"]

            if severity == "critical":
                st.error(msg)
            elif severity == "warning":
                st.warning(msg)
            else:
                st.info(msg)

            choice = st.radio(
                issue["question"],
                options,
                key=key,
            )
            st.session_state.issue_strategies[key] = choice

    st.markdown("---")
    st.markdown("### Global Preprocessing Settings")

    # Scaling
    scaler_choice = st.selectbox(
        "Feature Scaling Method",
        ["StandardScaler", "MinMaxScaler", "RobustScaler", "None"],
        index=0,
    )

    # Encoding
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    encoding_strategies: Dict[str, str] = {}
    if len(categorical_cols) > 0:
        st.markdown("#### Categorical Encoding")
        for col in categorical_cols:
            encoding = st.radio(
                f"Encoding for {col}",
                ["One-Hot Encoding", "Label Encoding", "Ordinal Encoding"],
                key=f"encoding_{col}",
            )
            encoding_strategies[col] = encoding

    # Feature engineering
    st.markdown("#### Feature Engineering (Optional)")
    use_polynomial = st.checkbox("Create polynomial features for numeric columns")

    # Train-test split
    st.markdown("#### Train-Test Split")
    test_size_pct = st.slider("Test Set Size (%)", 10, 40, 20, 5)
    random_state = st.number_input("Random State", 0, 1000, 42)

    st.markdown("---")
    st.markdown("### Confirmation")

    if st.session_state.issue_strategies:
        st.write("**Selected issue handling strategies:**")
        st.json(st.session_state.issue_strategies)

    apply_btn = st.button("Apply All Preprocessing")
    reset_btn = st.button("Reset Selections")

    if reset_btn:
        st.session_state.issue_strategies = {}
        st.info("Selections reset. Reconfigure preprocessing options.")

    if apply_btn:
        with st.spinner("Applying preprocessing..."):
            (
                processed_df,
                train_test_data,
                preprocess_summary,
            ) = apply_preprocessing_from_strategies(
                df=df,
                target_col=target_col,
                issue_strategies=st.session_state.issue_strategies,
                scaler_choice=scaler_choice,
                encoding_strategies=encoding_strategies,
                test_size=test_size_pct / 100.0,
                random_state=int(random_state),
                use_polynomial=use_polynomial,
            )

        st.session_state.processed_df = processed_df
        st.session_state.train_test_data = train_test_data
        st.success("✅ Preprocessing applied.")
        st.session_state.current_step = max(st.session_state.current_step, 4)

        st.markdown("#### Preprocessing Summary")
        st.json(preprocess_summary)

        st.markdown("#### Processed Data Preview")
        st.write(f"Shape: {processed_df.shape}")
        st.dataframe(processed_df.head())

        csv = processed_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download Processed Dataset",
            csv,
            "processed_dataset.csv",
            "text/csv",
        )


def page_training():
    if st.session_state.train_test_data is None:
        st.warning(
            "Please apply preprocessing first on the 'Preprocessing' page "
            "to generate train-test split."
        )
        return

    st.subheader("🏋️ Model Training & Hyperparameter Optimization")

    X_train, X_test, y_train, y_test = st.session_state.train_test_data

    search_method = st.radio(
        "Hyperparameter Optimization Method",
        ["GridSearchCV", "RandomizedSearchCV"],
    )

    train_btn = st.button("Train All Models")

    if train_btn:
        with st.spinner("Training models..."):
            progress_bar = st.progress(0)
            status_text = st.empty()

            results = train_all_models(
                X_train, y_train, search_method, progress_bar, status_text
            )

        st.session_state.model_results = results
        st.success("✅ All models trained successfully!")
        st.session_state.current_step = max(st.session_state.current_step, 5)

        st.markdown("### Cross-Validation Results")
        cv_df = pd.DataFrame(
            [
                {
                    "Model": name,
                    "CV F1-Score": cfg["cv_score"],
                    "Training Time (s)": cfg["training_time"],
                }
                for name, cfg in results.items()
            ]
        )
        st.dataframe(cv_df)


def page_results():
    if not st.session_state.model_results:
        st.warning(
            "Please train the models first on the 'Model Training' page."
        )
        return
    if st.session_state.train_test_data is None:
        st.warning(
            "Train-test data not found. Please re-run preprocessing and training."
        )
        return

    st.subheader("📊 Results & Model Comparison")

    X_train, X_test, y_train, y_test = st.session_state.train_test_data

    if not st.session_state.evaluation_results:
        with st.spinner("Evaluating models..."):
            eval_results = evaluate_all_models(
                st.session_state.model_results, X_test, y_test
            )
        st.session_state.evaluation_results = eval_results

    comparison_df = st.session_state.evaluation_results["comparison_df"]
    st.markdown("### Model Comparison Table")
    st.dataframe(
        comparison_df.style.highlight_max(
            subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            color="lightgreen",
        ).highlight_min(subset=["Training Time (s)"], color="lightblue")
    )

    sort_metric = st.selectbox(
        "Sort models by:",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC",
            "Training Time (s)",
        ],
    )
    ascending = st.checkbox("Ascending order", value=False)
    sorted_df = comparison_df.sort_values(by=sort_metric, ascending=ascending)
    st.markdown("### Sorted Models")
    st.dataframe(sorted_df)

    # Visual comparisons
    render_model_evaluation_tabs(
        st.session_state.evaluation_results,
        st.session_state.model_results,
        X_test,
        y_test,
    )

    # Best model selection
    st.markdown("---")
    st.markdown("### Best Model Selection")
    best_model_name = st.selectbox(
        "Select your preferred model:",
        comparison_df["Model"].tolist(),
    )
    st.session_state.best_model_name = best_model_name
    best_model = st.session_state.model_results[best_model_name]["model"]
    st.success(f"✅ Selected: {best_model_name}")
    st.json(st.session_state.model_results[best_model_name]["best_params"])

    # Download comparison
    csv = comparison_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download Comparison Table (CSV)",
        csv,
        "model_comparison.csv",
        "text/csv",
    )


def page_report():
    if (
        st.session_state.df is None
        or not st.session_state.evaluation_results
        or st.session_state.best_model_name is None
    ):
        st.warning(
            "Please complete previous steps (Upload, EDA, Preprocessing, Training, Results) first."
        )
        return

    st.subheader("📄 Auto-Generated Report")

    df = st.session_state.df
    target_col = st.session_state.target_col
    eda_results = st.session_state.eda_results
    preprocessing_steps = {
        "missing": st.session_state.issue_strategies,
        "outliers": st.session_state.issue_strategies,
        "scaling": "N/A",
        "encoding": "N/A",
        "feature_eng": "N/A",
    }
    model_results = st.session_state.evaluation_results
    best_model_name = st.session_state.best_model_name

    dataset_info = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "features": [c for c in df.columns if c != target_col],
        "target": target_col,
        "class_dist": df[target_col].value_counts().to_dict()
        if target_col in df.columns
        else {},
    }

    if st.button("Generate Report"):
        with st.spinner("Generating report..."):
            pdf_report, html_report = generate_report(
                dataset_info=dataset_info,
                eda_results=eda_results or {},
                preprocessing_steps=preprocessing_steps,
                model_results=model_results,
                best_model=best_model_name,
            )

        if html_report:
            st.success("✅ HTML report generated.")
            st.download_button(
                "📄 Download Report (HTML)",
                html_report,
                "automl_report.html",
                "text/html",
            )
        if pdf_report:
            st.success("✅ PDF report generated.")
            st.download_button(
                "📄 Download Complete Report (PDF)",
                pdf_report,
                "automl_report.pdf",
                "application/pdf",
            )
        if not pdf_report:
            st.info(
                "PDF generation requires additional system dependencies (wkhtmltopdf). "
                "If unavailable, use the HTML report instead."
            )


def main():
    init_session_state()
    page = sidebar_navigation()
    render_header()

    if page == "Upload Dataset":
        page_upload()
    elif page == "EDA":
        page_eda()
    elif page == "Preprocessing":
        page_preprocessing()
    elif page == "Model Training":
        page_training()
    elif page == "Results":
        page_results()
    elif page == "Report":
        page_report()


if __name__ == "__main__":
    main()


