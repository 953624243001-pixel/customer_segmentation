from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


@dataclass
class TrainingArtifacts:
    preprocessor: ColumnTransformer
    kmeans: KMeans
    cluster_classifier: Pipeline
    feature_columns: list[str]
    cluster_summary: pd.DataFrame
    recommendation_map: dict[int, str]


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = df.copy()
    categorical_cols = [c for c in df.columns if df[c].dtype == "O"]
    numeric_cols = [c for c in df.columns if c not in categorical_cols]
    return df, numeric_cols, categorical_cols


def find_optimal_k(X_scaled: np.ndarray, k_min: int = 2, k_max: int = 10) -> pd.DataFrame:
    records = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        model.fit(X_scaled)
        records.append({"k": k, "inertia": model.inertia_})
    return pd.DataFrame(records)


def build_recommendation_logic(cluster_summary: pd.DataFrame) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for _, row in cluster_summary.iterrows():
        c = int(row["Cluster"])
        income = row.get("Annual_Income", 0)
        spending = row.get("Spending_Score", 0)
        if income >= 90000 and spending >= 65:
            mapping[c] = "Recommend premium bundles, loyalty VIP offers, and early-access products."
        elif income < 50000 and spending < 45:
            mapping[c] = "Recommend discount packs, essentials, and coupon-driven promotions."
        else:
            mapping[c] = "Recommend balanced offers, seasonal products, and cross-sell bundles."
    return mapping


def train_models(df: pd.DataFrame, n_clusters: int = 4) -> tuple[TrainingArtifacts, pd.DataFrame]:
    X, num_cols, cat_cols = prepare_features(df)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ],
        remainder="drop",
    )

    X_scaled = preprocessor.fit_transform(X)

    # Main unsupervised model
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    clusters = kmeans.fit_predict(X_scaled)

    modeled_df = df.copy()
    modeled_df["Cluster"] = clusters

    # Supervised upgrade: predict cluster from original features for new users.
    X_train, X_test, y_train, y_test = train_test_split(
        X, clusters, test_size=0.2, random_state=42, stratify=clusters
    )
    classifier = Pipeline(
        steps=[
            (
                "preprocess",
                ColumnTransformer(
                    transformers=[
                        ("num", StandardScaler(), num_cols),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                    ]
                ),
            ),
            ("model", RandomForestClassifier(n_estimators=300, random_state=42)),
        ]
    )
    classifier.fit(X_train, y_train)
    y_pred = classifier.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)

    cluster_summary = (
        modeled_df.groupby("Cluster")
        .agg(
            Customers=("Cluster", "count"),
            Age=("Age", "mean"),
            Annual_Income=("Annual_Income", "mean"),
            Spending_Score=("Spending_Score", "mean"),
        )
        .reset_index()
        .round(2)
    )

    recommendation_map = build_recommendation_logic(cluster_summary)

    feature_cols = list(X.columns)
    artifacts = TrainingArtifacts(
        preprocessor=preprocessor,
        kmeans=kmeans,
        cluster_classifier=classifier,
        feature_columns=feature_cols,
        cluster_summary=cluster_summary,
        recommendation_map=recommendation_map,
    )
    return artifacts, pd.DataFrame(report).transpose()


def save_artifacts(artifacts: TrainingArtifacts, output_dir: str = "artifacts") -> None:
    import os

    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(artifacts, f"{output_dir}/segmentation_artifacts.joblib")


def load_artifacts(path: str = "artifacts/segmentation_artifacts.joblib") -> TrainingArtifacts:
    return joblib.load(path)
