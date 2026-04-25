import argparse
import os

import pandas as pd

from src.data_utils import clean_data, create_sample_dataset, load_dataset
from src.modeling import find_optimal_k, save_artifacts, train_models


def run_training(input_csv: str | None, output_dir: str, n_clusters: int) -> None:
    if input_csv:
        df = load_dataset(input_csv)
    else:
        df = create_sample_dataset()

    df = clean_data(df)
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(f"{output_dir}/cleaned_data.csv", index=False)

    from src.modeling import prepare_features
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    X, num_cols, cat_cols = prepare_features(df)
    tmp_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    X_scaled = tmp_preprocessor.fit_transform(X)
    elbow_df = find_optimal_k(X_scaled)
    elbow_df.to_csv(f"{output_dir}/elbow_scores.csv", index=False)

    artifacts, clf_report = train_models(df, n_clusters=n_clusters)
    save_artifacts(artifacts, output_dir=output_dir)
    artifacts.cluster_summary.to_csv(f"{output_dir}/cluster_summary.csv", index=False)
    clf_report.to_csv(f"{output_dir}/classifier_report.csv")

    print("Training completed.")
    print(f"Artifacts saved in: {output_dir}")
    print(artifacts.cluster_summary)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Customer segmentation training pipeline")
    parser.add_argument("--input_csv", type=str, default=None, help="Path to input CSV file")
    parser.add_argument("--output_dir", type=str, default="artifacts", help="Artifacts output directory")
    parser.add_argument("--n_clusters", type=int, default=4, help="Number of clusters")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(args.input_csv, args.output_dir, args.n_clusters)
