# Customer Segmentation Project (End-to-End)

This project groups customers by behavior using **K-Means clustering**, then adds a **prediction model** to classify new customers into discovered segments.  
It also includes a **Streamlit dashboard** for interactive analysis, visualization, and customer recommendation logic.

## What You Get

- Customer groups (clusters)
- EDA insights (who spends more, relation between income and spending)
- Cluster prediction model for new customers
- Recommendation logic by segment
- Resume-ready Streamlit app

## Project Structure

```
customer segmentation/
├── app.py
├── run.bat
├── sample_customers.csv
├── train_pipeline.py
├── requirements.txt
├── artifacts/                     # Generated after training/saving
└── src/
    ├── data_utils.py
    └── modeling.py
```

## Setup

1. Create and activate virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. (Windows) One-click launch:

```bash
run.bat
```

## Option A: Train from CLI

Use sample data:

```bash
python train_pipeline.py
```

Use your own CSV:

```bash
python train_pipeline.py --input_csv "path/to/your/customers.csv" --n_clusters 4
```

Generated outputs in `artifacts/`:

- `cleaned_data.csv`
- `elbow_scores.csv`
- `cluster_summary.csv`
- `classifier_report.csv`
- `segmentation_artifacts.joblib`

## Option B: Run Dashboard

```bash
streamlit run app.py
```

Dashboard features:

- Upload dataset (or use sample data)
- Auto cleaning + preprocessing
- EDA charts:
  - Bar chart (Gender vs Spending Score)
  - Scatter chart (Income vs Spending Score)
- Elbow method
- K-Means training and cluster visualization
- Cluster summary table
- Cluster prediction form for new customer
- Recommendation logic by cluster
- KPI cards for quick business overview
- Better UI styling for cleaner presentation

## Expected Input Columns

Required:

- `Age`
- `Gender`
- `Annual_Income` (or `Income`)
- `Spending_Score`

Optional (supported if present):

- `Last_Purchase_Amount`
- `Purchase_Frequency_Per_Month`
- `Preferred_Category`

## Daily Plan (7 Days)

- Day 1: Dataset + cleaning
- Day 2: EDA
- Day 3: K-Means + elbow
- Day 4: Cluster visualization
- Day 5: Prediction model
- Day 6: Streamlit app
- Day 7: Final polish + GitHub README

## Resume Bullet (You Can Use)

"Built an end-to-end customer segmentation system using K-Means and Random Forest, deployed with Streamlit for interactive insights, cluster prediction, and recommendation logic."

## Notes

- If no CSV is uploaded, the app generates realistic synthetic customer data.
- A ready-to-use `sample_customers.csv` is included for instant testing.
- You can tune `n_clusters` from the dashboard slider.
- Recommendation logic is rule-based and can be replaced with product-level recommender logic later.
