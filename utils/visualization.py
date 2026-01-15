from typing import Dict, Any

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st


def render_eda_tabs(
    df: pd.DataFrame,
    target_col: str,
    eda_results: Dict[str, Any],
) -> None:
    """Render EDA results in Streamlit tabs."""
    missing_tab, outlier_tab, corr_tab, dist_tab, cat_tab = st.tabs(
        ["Missing Values", "Outliers", "Correlations", "Distributions", "Categorical"]
    )

    with missing_tab:
        st.markdown("#### Missing Value Analysis")
        st.dataframe(eda_results["missing_summary"])

        # Bar chart of missing %
        ms = eda_results["missing_summary"]
        if not ms.empty:
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.barplot(
                data=ms,
                x="Feature",
                y="Missing %",
                ax=ax,
                color="salmon",
            )
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
            st.pyplot(fig)

        # Heatmap
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        sns.heatmap(df.isnull(), cbar=False, yticklabels=False, ax=ax2)
        ax2.set_title("Missing Data Heatmap")
        st.pyplot(fig2)

    with outlier_tab:
        st.markdown("#### Outlier Detection (IQR & Z-score)")
        st.write("**IQR-based outliers:**")
        st.dataframe(eda_results["outliers_iqr"])
        st.write("**Z-score-based outliers:**")
        st.dataframe(eda_results["outliers_z"])

        # Boxplots for numeric features
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.boxplot(x=df[col], ax=ax)
            ax.set_title(f"Boxplot - {col}")
            st.pyplot(fig)

    with corr_tab:
        st.markdown("#### Correlation Analysis")
        corr_matrix = eda_results["corr_matrix"]
        if corr_matrix is not None and not corr_matrix.empty:
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(
                corr_matrix,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                ax=ax,
            )
            ax.set_title("Correlation Heatmap")
            st.pyplot(fig)
        st.markdown("**Highly correlated feature pairs (|corr| >= 0.8):**")
        st.dataframe(eda_results["high_correlations"])

    with dist_tab:
        st.markdown("#### Distributions of Numerical Features")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        stats = eda_results["dist_summary"]
        st.dataframe(stats)

        for col in numeric_cols:
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.histplot(df[col].dropna(), kde=True, ax=ax)
            ax.set_title(f"Distribution - {col}")
            ax.axvline(df[col].mean(), color="red", linestyle="--", label="Mean")
            ax.axvline(df[col].median(), color="green", linestyle=":", label="Median")
            ax.legend()
            st.pyplot(fig)

    with cat_tab:
        st.markdown("#### Categorical Feature Analysis")
        st.dataframe(eda_results["cat_cardinality"])

        cat_cols = df.select_dtypes(include=["object", "category"]).columns
        for col in cat_cols:
            vc = df[col].value_counts()
            st.markdown(f"**{col}** (unique: {vc.shape[0]})")
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.barplot(x=vc.index.astype(str), y=vc.values, ax=ax)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
            ax.set_ylabel("Count")
            st.pyplot(fig)

            if vc.shape[0] <= 10:
                fig2, ax2 = plt.subplots(figsize=(4, 4))
                ax2.pie(vc.values, labels=vc.index.astype(str), autopct="%1.1f%%")
                ax2.set_title(f"{col} (Pie Chart)")
                st.pyplot(fig2)


def render_model_evaluation_tabs(
    eval_results: Dict[str, Any],
    model_results: Dict[str, Any],
    X_test,
    y_test,
) -> None:
    """Render model evaluation plots in tabs."""
    overview_tab, cm_tab, roc_tab = st.tabs(
        ["Overview", "Confusion Matrices", "ROC Curves"]
    )

    comparison_df = eval_results["comparison_df"]
    per_model = eval_results["per_model_details"]

    with overview_tab:
        st.markdown("#### Metrics Overview")
        st.dataframe(comparison_df)

    with cm_tab:
        st.markdown("#### Confusion Matrices")
        for name, details in per_model.items():
            cm = details["confusion_matrix"]
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_title(f"Confusion Matrix - {name}")
            ax.set_ylabel("True Label")
            ax.set_xlabel("Predicted Label")
            st.pyplot(fig)

    with roc_tab:
        st.markdown("#### ROC Curves (Binary Classification)")
        for name, details in per_model.items():
            roc_data = details["roc"]
            if roc_data is None:
                continue
            fpr = roc_data["fpr"]
            tpr = roc_data["tpr"]
            auc_val = roc_data["auc"]
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})")
            ax.plot([0, 1], [0, 1], "k--", label="Random")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("ROC Curve")
            ax.legend()
            st.pyplot(fig)





