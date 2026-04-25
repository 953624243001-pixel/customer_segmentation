import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.data_utils import clean_data, create_sample_dataset, load_dataset, standardize_columns
from src.modeling import (
    TrainingArtifacts,
    find_optimal_k,
    load_artifacts,
    save_artifacts,
    train_models,
)

st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")
sns.set_style("whitegrid")

st.markdown(
    """
    <style>
    .main {
        background: linear-gradient(180deg, #f8fbff 0%, #ffffff 35%);
    }
    .hero-card {
        padding: 1rem 1.2rem;
        border-radius: 14px;
        background: #eef6ff;
        border: 1px solid #d7e9ff;
        margin-bottom: 1rem;
    }
    .small-note {
        color: #4d5b6a;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_sample_data():
    return create_sample_dataset()


@st.cache_resource
def train_and_cache(df: pd.DataFrame, n_clusters: int) -> tuple[TrainingArtifacts, pd.DataFrame]:
    artifacts, report = train_models(df, n_clusters=n_clusters)
    return artifacts, report


def plot_elbow(df: pd.DataFrame):
    from src.modeling import prepare_features
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    X, num_cols, cat_cols = prepare_features(df)
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    Xs = pre.fit_transform(X)
    elbow = find_optimal_k(Xs)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(elbow["k"], elbow["inertia"], marker="o")
    ax.set_title("Elbow Method")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia")
    st.pyplot(fig)


def plot_basic_eda(df: pd.DataFrame):
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        if "Gender" in df.columns:
            sns.barplot(data=df, x="Gender", y="Spending_Score", estimator="mean", ax=ax)
            ax.set_title("Average Spending Score by Gender")
            st.pyplot(fig)
        else:
            st.info("Gender column not found for bar chart.")

    with col2:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.scatterplot(data=df, x="Annual_Income", y="Spending_Score", alpha=0.7, ax=ax)
        ax.set_title("Income vs Spending Score")
        st.pyplot(fig)


def plot_clusters(df_with_cluster: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=df_with_cluster,
        x="Annual_Income",
        y="Spending_Score",
        hue="Cluster",
        palette="tab10",
        alpha=0.8,
        ax=ax,
    )
    ax.set_title("Customer Segments (Income vs Spending)")
    st.pyplot(fig)


def main():
    st.title("Customer Segmentation + Cluster Prediction")
    st.markdown(
        """
        <div class="hero-card">
            <b>End-to-End Workflow:</b> Upload data (or use sample), run EDA, segment customers with K-Means,
            then predict the cluster for a new customer and get targeted recommendation logic.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Tip: Use `sample_customers.csv` to test quickly.")

    left, right = st.columns([2, 1])
    with left:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
    with right:
        n_clusters = st.slider("Select number of clusters (K)", min_value=2, max_value=10, value=4)

    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        raw_df = standardize_columns(raw_df)
    else:
        raw_df = get_sample_data()

    try:
        df = clean_data(raw_df)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    st.subheader("Preview")
    st.dataframe(df.head(15), use_container_width=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", len(df))
    c2.metric("Avg Income", f"{df['Annual_Income'].mean():,.0f}")
    c3.metric("Avg Spending", f"{df['Spending_Score'].mean():.1f}")
    c4.metric("Unique Categories", int(df["Preferred_Category"].nunique()) if "Preferred_Category" in df.columns else 0)

    st.subheader("Step 1: EDA")
    plot_basic_eda(df)

    st.subheader("Step 2: Elbow Method")
    plot_elbow(df)

    st.subheader("Step 3: Train K-Means + Classifier")
    artifacts, clf_report = train_and_cache(df, n_clusters=n_clusters)

    transformed = artifacts.preprocessor.transform(df[artifacts.feature_columns])
    assigned = artifacts.kmeans.predict(transformed)
    df_clustered = df.copy()
    df_clustered["Cluster"] = assigned

    st.subheader("Cluster Visualization")
    plot_clusters(df_clustered)

    st.subheader("Cluster Summary")
    st.dataframe(artifacts.cluster_summary, use_container_width=True)

    st.subheader("Classifier Quality (Predict Cluster)")
    st.dataframe(clf_report, use_container_width=True)

    st.subheader("Recommendation Logic")
    rec_df = pd.DataFrame(
        [
            {"Cluster": cluster, "Recommendation": rec}
            for cluster, rec in artifacts.recommendation_map.items()
        ]
    )
    st.dataframe(rec_df, use_container_width=True)

    st.subheader("Predict New Customer Cluster")
    with st.form("prediction_form"):
        age = st.number_input("Age", min_value=15, max_value=100, value=30)
        gender = st.selectbox("Gender", options=["Male", "Female"])
        annual_income = st.number_input("Annual Income", min_value=1000, max_value=500000, value=50000)
        spending_score = st.number_input("Spending Score", min_value=1, max_value=100, value=50)

        # Optional fields with safe defaults.
        last_purchase = st.number_input("Last Purchase Amount", min_value=0.0, value=300.0)
        purchase_freq = st.number_input("Purchase Frequency Per Month", min_value=0.0, value=4.0)
        preferred_category = st.selectbox(
            "Preferred Category",
            options=["Premium", "Electronics", "Fashion", "Groceries", "Discount", "Essentials", "Home", "Beauty", "Sports"],
        )

        submitted = st.form_submit_button("Predict Cluster")

    if submitted:
        row = {
            "Age": age,
            "Gender": gender,
            "Annual_Income": annual_income,
            "Spending_Score": spending_score,
            "Last_Purchase_Amount": last_purchase,
            "Purchase_Frequency_Per_Month": purchase_freq,
            "Preferred_Category": preferred_category,
        }
        input_df = pd.DataFrame([row])

        for col in artifacts.feature_columns:
            if col not in input_df.columns:
                if col in ["Gender", "Preferred_Category"]:
                    input_df[col] = "Unknown"
                else:
                    input_df[col] = 0
        input_df = input_df[artifacts.feature_columns]

        pred_cluster = int(artifacts.cluster_classifier.predict(input_df)[0])
        rec = artifacts.recommendation_map.get(
            pred_cluster, "Recommend mixed products and test offers."
        )

        st.success(f"Predicted Cluster: {pred_cluster}")
        st.info(f"Recommended Action: {rec}")

    st.subheader("Save Trained Artifacts")
    if st.button("Save model artifacts locally"):
        os.makedirs("artifacts", exist_ok=True)
        save_artifacts(artifacts, output_dir="artifacts")
        st.success("Saved to artifacts/segmentation_artifacts.joblib")


if __name__ == "__main__":
    main()
