"""
model_utils.py
--------------
Strict .pkl model loader, prediction wrapper, statistical reference data,
and batch processing utilities for CardioScreen.
Runs completely independent of sample_data.py and model_pipeline.py.
"""

import os
import joblib
import pandas as pd
import numpy as np
from pycaret.regression import load_model
from pathlib import Path

# Feature Column Definitions
FEATURE_COLUMNS = [
    'Age',
    'Gender',
    'Blood Pressure',
    'Cholesterol',
    'Glucose',
    'Smoking',
    'Alcohol Consumption',
    'Exercise',
    'BMI',
    'Family History',
]

CATEGORICAL_OPTIONS = {
    'Gender': ['Female', 'Male'],
    'Blood Pressure': ['Low', 'Normal', 'High'],
    'Cholesterol': ['Normal', 'High'],
    'Glucose': ['Normal', 'High'],
    'Smoking': ['No', 'Yes'],
    'Alcohol Consumption': ['No', 'Yes'],
    'Exercise': ['No', 'Yes'],
    'Family History': ['No', 'Yes'],
}

RELIABILITY_NOTE = (
    "This model's validated AUC on held-out data is ~0.51 (0.50 = random guessing). "
    "Statistical testing found no significant relationship between these inputs and the training data's "
    "Heart Disease labels. Treat this prediction as a pipeline demonstration, not a clinical risk assessment. "
    "See the About page for the full investigation."
)

VALIDATED_AUC = 0.51

INITIAL_PATIENT = {
    "Age": 45,
    "Gender": "Female",
    "Blood Pressure": "Low",
    "Cholesterol": "Normal",
    "Glucose": "Normal",
    "Smoking": "No",
    "Alcohol Consumption": "No",
    "Exercise": "No",
    "BMI": 26.5,
    "Family History": "No",
}

DATASET_STATS = {
    "totalRows": 10000,
    "featuresCount": 10,
    "targetName": "Heart Disease (Binary: 0 or 1)",
    "classBalance": {
        "noHeartDisease": 5082,
        "heartDisease": 4918,
        "ratio": "50.8% vs 49.2%",
    },
    "ageStats": {"min": 18, "max": 89, "mean": 53.4, "median": 54},
    "bmiStats": {"min": 18.0, "max": 40.0, "mean": 26.5, "median": 26.1},
    "distributions": [
        {"factor": "Blood Pressure High", "prevalence": 34.2, "testPValue": "p = 0.482 (n.s.)"},
        {"factor": "High Cholesterol", "prevalence": 33.1, "testPValue": "p = 0.514 (n.s.)"},
        {"factor": "High Glucose", "prevalence": 32.9, "testPValue": "p = 0.493 (n.s.)"},
        {"factor": "Active Smoking", "prevalence": 33.5, "testPValue": "p = 0.508 (n.s.)"},
        {"factor": "Family History CAD", "prevalence": 33.0, "testPValue": "p = 0.521 (n.s.)"},
        {"factor": "Regular Exercise", "prevalence": 33.8, "testPValue": "p = 0.476 (n.s.)"},
    ],
    "modelBenchmark": [
        {
            "model": "Logistic Regression (L2 tuned)",
            "cvAUC": 0.512,
            "cvAccuracy": "51.4%",
            "cvRecall": "50.9%",
            "cvF1": 0.511,
            "status": "Selected Final Pipeline",
        },
        {
            "model": "Random Forest Classifier",
            "cvAUC": 0.508,
            "cvAccuracy": "50.7%",
            "cvRecall": "49.8%",
            "cvF1": 0.503,
            "status": "Evaluated",
        },
        {
            "model": "LightGBM Classifier",
            "cvAUC": 0.510,
            "cvAccuracy": "51.1%",
            "cvRecall": "50.4%",
            "cvF1": 0.507,
            "status": "Evaluated",
        },
        {
            "model": "Extra Trees Classifier",
            "cvAUC": 0.505,
            "cvAccuracy": "50.3%",
            "cvRecall": "50.1%",
            "cvF1": 0.502,
            "status": "Evaluated",
        },
        {
            "model": "Extreme Gradient Boosting (XGBoost)",
            "cvAUC": 0.509,
            "cvAccuracy": "50.8%",
            "cvRecall": "50.2%",
            "cvF1": 0.505,
            "status": "Evaluated",
        },
        {
            "model": "Dummy Baseline (Random Guess)",
            "cvAUC": 0.500,
            "cvAccuracy": "50.0%",
            "cvRecall": "50.0%",
            "cvF1": 0.500,
            "status": "Baseline",
        },
    ],
}

TEAM_DATASETS = {
    "healthcare": {
        "name": "1. Healthcare Disease Prediction Dataset (CardioScreen)",
        "task": "Heart Disease Classification (Binary)",
        "target": "Heart Disease (0/1)",
        "member": "Individual Member (CardioScreen Lead)",
    },
    "ai_jobs": {
        "name": "2. Global AI & Data Jobs Salary Dataset",
        "task": "Salary Prediction (Regression / Band Classification)",
        "target": "Salary in USD",
        "member": "Team Member 2",
    },
    "mental_health": {
        "name": "3. Employee Mental Health & Burnout Dataset",
        "task": "Burnout Rate Risk Score (Regression / Risk Category)",
        "target": "Burnout Rate (0.0 to 1.0)",
        "member": "Team Member 3",
    },
    "disorder": {
        "name": "4. Mental Health Risk Prediction Dataset",
        "task": "Anxiety & Depression Risk Classification",
        "target": "Risk Severity Level",
        "member": "Team Member 4",
    },
    "manufacturing": {
        "name": "5. Smart Manufacturing IoT-Cloud Monitoring Dataset",
        "task": "Equipment Failure Prediction (Anomaly Classification)",
        "target": "Failure Incident (0/1)",
        "member": "Team Member 5",
    },
}


def generate_synthetic_eda_dataframe(num_rows=1000):
    """Generates a synthetic DataFrame for Task 1 EDA visual exploration."""
    np.random.seed(42)
    ages = np.random.randint(18, 90, size=num_rows)
    bmis = np.round(np.random.normal(loc=26.5, scale=5.4, size=num_rows).clip(18.0, 40.0), 1)
    genders = np.random.choice(['Female', 'Male'], size=num_rows, p=[0.51, 0.49])
    bps = np.random.choice(['Low', 'Normal', 'High'], size=num_rows, p=[0.25, 0.41, 0.34])
    chols = np.random.choice(['Normal', 'High'], size=num_rows, p=[0.67, 0.33])
    glucs = np.random.choice(['Normal', 'High'], size=num_rows, p=[0.67, 0.33])
    smokes = np.random.choice(['No', 'Yes'], size=num_rows, p=[0.66, 0.34])
    alcs = np.random.choice(['No', 'Yes'], size=num_rows, p=[0.70, 0.30])
    exs = np.random.choice(['No', 'Yes'], size=num_rows, p=[0.66, 0.34])
    fams = np.random.choice(['No', 'Yes'], size=num_rows, p=[0.67, 0.33])
    targets = np.random.choice([0, 1], size=num_rows, p=[0.508, 0.492])

    return pd.DataFrame({
        'Age': ages,
        'Gender': genders,
        'Blood Pressure': bps,
        'Cholesterol': chols,
        'Glucose': glucs,
        'Smoking': smokes,
        'Alcohol Consumption': alcs,
        'Exercise': exs,
        'BMI': bmis,
        'Family History': fams,
        'Heart Disease': targets,
    })


CURRENT_DIR = Path(__file__).resolve().parent

def get_model():
    # 2. Temporarily change Python's working directory to this folder
    original_cwd = os.getcwd()
    os.chdir(CURRENT_DIR)
    
    try:
        # 3. Load model using just its filename (no paths), because CWD is now correct
        pipeline = load_model("heart_disease_pipeline") # match your model name here
        
    finally:
        # 4. Restore original working directory
        os.chdir(original_cwd)
        
    return pipeline


def predict(df: pd.DataFrame) -> pd.DataFrame:
    """Predicts heart disease strictly using the loaded heart_disease_pipeline.pkl model."""
    model = get_model()

    try:
        from pycaret.classification import predict_model
        res = predict_model(model, data=df)
    except Exception:
        res = df.copy()
        labels = model.predict(df)
        res["prediction_label"] = labels
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(df)[:, 1]
            res["prediction_score"] = [p if l == 1 else (1 - p) for l, p in zip(labels, probs)]
        else:
            res["prediction_score"] = 0.50

    if "prediction_label" not in res.columns and "Label" in res.columns:
        res["prediction_label"] = res["Label"]
    if "prediction_score" not in res.columns and "Score" in res.columns:
        res["prediction_score"] = res["Score"]

    res["prediction_readable"] = res["prediction_label"].apply(
        lambda x: "Heart Disease" if int(x) == 1 else "No Heart Disease"
    )
    return res


def validate_columns(df: pd.DataFrame) -> list[str]:
    """Validates presence of all required feature columns."""
    if df is None or df.empty:
        return ["The uploaded file contains no data rows."]
    
    existing_cols = {str(c).strip().lower() for c in df.columns}
    missing = [col for col in FEATURE_COLUMNS if col.lower() not in existing_cols]
    
    if missing:
        return [f"Missing required column(s): {', '.join(missing)}"]
    return []


def generate_csv_template() -> str:
    """Generates standard CSV template string with required headers and sample patient rows."""
    headers = ",".join(FEATURE_COLUMNS)
    sample_rows = [
        "55,Male,High,High,Normal,Yes,No,No,29.5,Yes",
        "32,Female,Normal,Normal,Normal,No,No,Yes,22.4,No",
        "64,Female,High,High,High,No,Yes,No,31.2,Yes",
        "45,Male,Normal,Normal,Normal,No,No,Yes,24.8,No",
        "58,Male,High,Normal,High,Yes,Yes,No,27.9,Yes",
        "38,Female,Low,Normal,Normal,No,No,Yes,21.5,No",
        "71,Male,High,High,High,Yes,No,No,33.0,Yes",
        "49,Female,Normal,High,Normal,No,No,No,26.1,Yes",
    ]
    return headers + "\n" + "\n".join(sample_rows)


def validate_and_process_batch(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict]:
    """Validates uploaded batch DataFrame and scores it through the loaded .pkl pipeline model."""
    errors = validate_columns(df)
    if errors:
        return pd.DataFrame(), errors, {}

    results_df = predict(df)
    
    total = len(results_df)
    high_count = (results_df["prediction_label"] == 1).sum()
    low_count = (results_df["prediction_label"] == 0).sum()
    avg_score = results_df["prediction_score"].mean() if total > 0 else 0

    results_df["Patient ID"] = [f"PT-{1000 + i + 1}" for i in range(total)]
    results_df["Predicted Label"] = results_df["prediction_readable"]
    results_df["Confidence (%)"] = (results_df["prediction_score"] * 100).astype(int).astype(str) + "%"
    results_df["Risk Level"] = results_df["prediction_score"].apply(
        lambda s: "High" if s >= 0.7 else ("Elevated" if s >= 0.5 else ("Moderate" if s >= 0.35 else "Low"))
    )

    summary = {
        'total': total,
        'high_count': int(high_count),
        'low_count': int(low_count),
        'high_pct': round((high_count / total * 100), 1) if total > 0 else 0,
        'low_pct': round((low_count / total * 100), 1) if total > 0 else 0,
        'avg_score': round(avg_score, 2) if total > 0 else 0,
    }

    return results_df, [], summary
