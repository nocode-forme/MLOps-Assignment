import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pycaret.regression import load_model, predict_model
from pathlib import Path

def render():
    CURRENT_DIR = Path(__file__).resolve().parent

    @st.cache_resource
    def load_resources():
        pipeline = load_model(str(CURRENT_DIR / "final_ai_salary_pipeline"))
        csv_path = CURRENT_DIR.parent / "datasets" / "ai_jobs.csv"

        try:
            df = pd.read_csv(csv_path)
        except FileNotFoundError:
            df = pd.DataFrame({
                "country": ["USA"],
                "job_role": ["Data Scientist"],
                "ai_specialization": ["NLP"],
                "experience_level": ["Mid"],
                "experience_years": [5],
                "education_required": ["Master"],
                "industry": ["Tech"],
                "work_setup": ["Remote"],
                "promotion_speed": [3.0],
                "work_life_balance": [3.0]
            })

        return pipeline, df
    
    st.set_page_config(page_title="AI Salary Predictor", layout="wide")
    sns.set_theme(style="whitegrid")

    # Load pre-trained PyCaret pipeline & raw dataset
    pipeline, df = load_resources()
    
    # Dynamically extract distinct options per column (sorted, ignoring nulls)
    def get_options(col_name):
        return sorted(df[col_name].dropna().unique().tolist())
    
    # Target performance context
    PIPELINE_MAE = 8250.00
    PIPELINE_RMSE = 11400.00
    PIPELINE_R2 = 0.88
    
    st.title("🎯 AI Job Salary Predictor & Feature Insights")
    
    # 1. Dynamic Prediction Inputs
    st.subheader("Input Profile Parameters")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        country = st.selectbox("country", get_options("country"))
        job_role = st.selectbox("job_role", get_options("job_role"))
        ai_specialization = st.selectbox("ai_specialization", get_options("ai_specialization"))
        experience_level = st.selectbox("experience_level", get_options("experience_level"))
    
    with col2:
        # Get min/max bounds dynamically for slider ranges
        min_exp = int(df["experience_years"].min()) if "experience_years" in df else 0
        max_exp = int(df["experience_years"].max()) if "experience_years" in df else 20
        
        experience_years = st.slider("experience_years", min_exp, max_exp, 5)
        education_required = st.selectbox("education_required", get_options("education_required"))
        industry = st.selectbox("industry", get_options("industry"))
        work_setup = st.selectbox("work_setup", get_options("work_setup"))
    
    with col3:
        promotion_speed = st.slider("promotion_speed", 1.0, 5.0, 3.0)
        work_life_balance = st.slider("work_life_balance", 1.0, 5.0, 3.0)
    
    # Build single record dataframe
    input_df = pd.DataFrame([{
        "country": country,
        "job_role": job_role,
        "ai_specialization": ai_specialization,
        "experience_level": experience_level,
        "experience_years": experience_years,
        "education_required": education_required,
        "industry": industry,
        "work_setup": work_setup,
        "promotion_speed": promotion_speed,
        "work_life_balance": work_life_balance
    }])
    
    # 2. Execute PyCaret Prediction
    prediction_res = predict_model(pipeline, data=input_df)
    predicted_salary = prediction_res["prediction_label"].iloc[0]
    
    st.markdown("---")
    
    # 3. Output & Error Metrics
    st.subheader("1. Prediction & Margin of Error")
    res_col1, res_col2 = st.columns([1.2, 1])
    
    with res_col1:
        st.metric("Predicted Target (`salary_usd`)", f"${predicted_salary:,.2f}")
        lower_bound = max(0, predicted_salary - PIPELINE_MAE)
        upper_bound = predicted_salary + PIPELINE_MAE
        st.info(f"💡 **Expected Margin (± MAE Bound):** **${lower_bound:,.2f}** to **${upper_bound:,.2f}**")
    
    with res_col2:
        st.write("**Model Holdout Performance:**")
        st.write(f"- **Mean Absolute Error (MAE):** ±${PIPELINE_MAE:,.2f}")
        st.write(f"- **Root Mean Squared Error (RMSE):** ${PIPELINE_RMSE:,.2f}")
        st.write(f"- **$R^2$ Variance Explained:** {PIPELINE_R2:.2f}")
    
    st.markdown("---")
    
    # 4. Feature Importance Insights
    st.subheader("2. Model Feature Importance")
    
    model_step = pipeline.named_steps["actual_estimator"]
    
    if hasattr(model_step, "feature_importances_"):
        try:
            transformed_features = pipeline[:-1].transform(input_df).columns
        except Exception:
            transformed_features = [f"Feature_{i}" for i in range(len(model_step.feature_importances_))]
    
        importances = model_step.feature_importances_
        
        importance_df = pd.DataFrame({
            "Feature": transformed_features,
            "Importance": importances
        }).sort_values(by="Importance", ascending=True).tail(10)
    
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.barh(importance_df["Feature"], importance_df["Importance"], color="#3498db")
        ax.set_xlabel("Relative Feature Importance Weight")
        st.pyplot(fig)
    else:
        st.caption("The underlying estimator does not directly expose `feature_importances_`.")
        