"""
Mental Health Risk Prediction — Streamlit App
================================================
Built from IT3385_242247L_Models.ipynb

Target variable (inferred from the notebook):
    mental_health_risk  (0 = Low, 1 = Moderate, 2 = High)

Model (inferred from the notebook):
    A CatBoost Classifier chosen by PyCaret's compare_models(), saved as a
    full PyCaret pipeline (preprocessing + model) via:
        save_model(best_model, 'catboost_mental_health_pipeline')
    This produces a file called 'catboost_mental_health_pipeline.pkl' which
    this app loads with PyCaret's load_model().

IMPORTANT NOTE ON SCOPE
------------------------
The notebook's setup() call was trained on all 25 columns of the original
dataset (24 features + target). The front-end blueprint you supplied only
asks the user 10 of those 24 questions (the ones EDA identified as most
important: gender, panic_attack_history, family_history_mental_illness,
depression_score, anxiety_score, work_stress_level, financial_stress_level,
social_support_score, sleep_hours, physical_activity_hours_per_week).

Because the saved PyCaret pipeline still expects a row with ALL of the
original training columns to run its internal preprocessing (imputation,
encoding, binning, scaling, feature selection) before it reaches the
CatBoost model, this app fills in the 14 columns NOT covered by your
blueprint with sensible dataset defaults (median for score/numeric columns,
a common category for text columns) taken from df.describe() /
df.head() in the notebook. These are marked clearly below (DEFAULT_VALUES)
so you can adjust them if your friend/teammates give you the real values,
or expose them as extra optional inputs later.
"""

import streamlit as st
import pandas as pd
import os
from pathlib import Path
from pycaret.classification import load_model

def render():

    # ---------------------------------------------------------------------
    # Page config
    # ---------------------------------------------------------------------
    st.set_page_config(
        page_title="Mental Health Risk Predictor",
        page_icon="🧠",
        layout="centered",
    )
    
    # ---------------------------------------------------------------------
    # Model loading
    # ---------------------------------------------------------------------
    MODEL_NAME = "catboost_mental_health_pipeline"  # .pkl produced by save_model()
    
    CURRENT_DIR = Path(__file__).resolve().parent
    
    @st.cache_resource
    def load_pipeline():
        # 2. Temporarily change Python's working directory to this folder
        original_cwd = os.getcwd()
        os.chdir(CURRENT_DIR)
        
        try:
        # 3. Load model using just its filename (no paths), because CWD is now correct
            pipeline = load_model(MODEL_NAME) # match your model name here
            
        finally:
            # 4. Restore original working directory
            os.chdir(original_cwd)
            
        return pipeline
    
    
    # ---------------------------------------------------------------------
    # Defaults for the 14 columns NOT part of the input blueprint.
    # Numeric defaults = dataset median from df.describe() in the notebook.
    # Categorical defaults = a common category observed in df.head().
    # Adjust these if you get better estimates (e.g. real mode values).
    # ---------------------------------------------------------------------
    DEFAULT_VALUES = {
        "age": 39,
        "marital_status": "Single",
        "education_level": "Bachelor",
        "employment_status": "Employed",
        "screen_time_hours_per_day": 6.5,
        "academic_pressure_level": 5,
        "job_satisfaction_score": 5,
        "working_hours_per_week": 45,
        "stress_level": 6,
        "mood_swings_frequency": 6,
        "concentration_difficulty_level": 5,
        "previous_mental_health_diagnosis": 0,
        "therapy_history": 1,
        "substance_use": 0,
    }
    
    RISK_LABELS = {0: "Low", 1: "Moderate", 2: "High"}
    RISK_COLORS = {0: "🟢", 1: "🟡", 2: "🔴"}
    
    # ---------------------------------------------------------------------
    # Header
    # ---------------------------------------------------------------------
    st.title("🧠 Mental Health Risk Predictor")
    st.write(
        "Answer the questions below and the model will estimate your "
        "**mental health risk level** (Low, Moderate, or High)."
    )
    st.divider()
    
    # ---------------------------------------------------------------------
    # 1. Demographic & History
    # ---------------------------------------------------------------------
    st.subheader("1. Demographic & History")
    
    gender = st.selectbox(
        "How do you identify your gender?",
        options=["Male", "Female", "Other"],
    )
    
    panic_attack_history_label = st.radio(
        "Have you ever experienced a panic attack?",
        options=["Yes", "No"],
        horizontal=True,
    )
    
    family_history_mental_illness_label = st.radio(
        "Is there a known history of mental illness in your immediate family?",
        options=["Yes", "No"],
        horizontal=True,
    )
    
    st.divider()
    
    # ---------------------------------------------------------------------
    # 2. Psychological & Stress Metrics
    # ---------------------------------------------------------------------
    st.subheader("2. Psychological & Stress Metrics")
    
    depression_score = st.slider(
        "Over the past two weeks, how would you rate your feelings of depression?",
        min_value=0, max_value=10, value=5,
    )
    
    anxiety_score = st.slider(
        "Over the past two weeks, how would you rate your overall anxiety levels?",
        min_value=0, max_value=10, value=5,
    )
    
    work_stress_level = st.slider(
        "How would you rate your current stress levels related to work or studies?",
        min_value=0, max_value=10, value=5,
    )
    
    financial_stress_level = st.slider(
        "How would you rate your current level of financial stress?",
        min_value=0, max_value=10, value=5,
    )
    
    social_support_score = st.slider(
        "How strong do you feel your social support system is "
        "(friends, family, community)?",
        min_value=0, max_value=10, value=5,
    )
    
    st.divider()
    
    # ---------------------------------------------------------------------
    # 3. Lifestyle Factors
    # ---------------------------------------------------------------------
    st.subheader("3. Lifestyle Factors")
    
    sleep_hours = st.slider(
        "On average, how many hours of sleep do you get per night?",
        min_value=0, max_value=24, value=7,
    )
    
    physical_activity_hours_per_week = st.number_input(
        "How many hours per week do you engage in moderate to vigorous "
        "physical activity?",
        min_value=0, max_value=168, value=5,
    )
    
    st.divider()
    
    # ---------------------------------------------------------------------
    # Predict
    # ---------------------------------------------------------------------
    if st.button("🔍 Predict My Mental Health Risk", type="primary", use_container_width=True):
    
        # Map the blueprint's Yes/No radio answers back to the 0/1 encoding
        # used in the original dataset (int64 columns in df.info()).
        panic_attack_history = 1 if panic_attack_history_label == "Yes" else 0
        family_history_mental_illness = 1 if family_history_mental_illness_label == "Yes" else 0
    
        # Assemble a single-row dataframe with ALL columns the pipeline expects.
        # The 10 blueprint answers are used as-is; the rest fall back to
        # DEFAULT_VALUES (see note at the top of this file).
        input_dict = {
            "age": DEFAULT_VALUES["age"],
            "gender": gender,
            "marital_status": DEFAULT_VALUES["marital_status"],
            "education_level": DEFAULT_VALUES["education_level"],
            "employment_status": DEFAULT_VALUES["employment_status"],
            "sleep_hours": float(sleep_hours),
            "physical_activity_hours_per_week": float(physical_activity_hours_per_week),
            "screen_time_hours_per_day": DEFAULT_VALUES["screen_time_hours_per_day"],
            "social_support_score": social_support_score,
            "work_stress_level": work_stress_level,
            "academic_pressure_level": DEFAULT_VALUES["academic_pressure_level"],
            "job_satisfaction_score": DEFAULT_VALUES["job_satisfaction_score"],
            "financial_stress_level": financial_stress_level,
            "working_hours_per_week": DEFAULT_VALUES["working_hours_per_week"],
            "anxiety_score": anxiety_score,
            "depression_score": depression_score,
            "stress_level": DEFAULT_VALUES["stress_level"],
            "mood_swings_frequency": DEFAULT_VALUES["mood_swings_frequency"],
            "concentration_difficulty_level": DEFAULT_VALUES["concentration_difficulty_level"],
            "panic_attack_history": panic_attack_history,
            "family_history_mental_illness": family_history_mental_illness,
            "previous_mental_health_diagnosis": DEFAULT_VALUES["previous_mental_health_diagnosis"],
            "therapy_history": DEFAULT_VALUES["therapy_history"],
            "substance_use": DEFAULT_VALUES["substance_use"],
        }
    
        input_df = pd.DataFrame([input_dict])
    
        try:
            from pycaret.classification import predict_model
    
            pipeline = load_pipeline()
            result = predict_model(pipeline, data=input_df, raw_score=True)
    
            pred_col = "prediction_label" if "prediction_label" in result.columns else "Label"
            predicted_class = int(result.loc[0, pred_col])
            risk_text = RISK_LABELS.get(predicted_class, str(predicted_class))
            risk_emoji = RISK_COLORS.get(predicted_class, "")
    
            st.divider()
            st.subheader("Result")
            st.markdown(f"### {risk_emoji} Predicted Mental Health Risk: **{risk_text}**")
    
            # Show class probabilities if PyCaret returned raw scores
            score_cols = [c for c in result.columns if c.startswith("prediction_score")]
            if score_cols:
                probs = {
                    RISK_LABELS.get(int(c.split("_")[-1]), c): float(result.loc[0, c])
                    for c in score_cols
                }
                st.write("**Confidence by class:**")
                st.bar_chart(pd.Series(probs))
    
            if risk_text == "High":
                st.warning(
                    "This result suggests a higher level of risk. Please consider "
                    "reaching out to a mental health professional or a trusted "
                    "support service."
                )
    
        except FileNotFoundError:
            st.error(
                f"Could not find the model file '{MODEL_NAME}.pkl'. "
                "Make sure it's in the same folder as this app "
                "(generated by save_model() in the notebook)."
            )
        except Exception as e:
            st.error(f"Something went wrong while generating the prediction: {e}")
    
    st.divider()
    st.caption(
        "This tool provides an automated estimate based on a machine learning "
        "model and is not a medical diagnosis. If you are in crisis, please "
        "contact a mental health professional or local emergency services."
    )
    