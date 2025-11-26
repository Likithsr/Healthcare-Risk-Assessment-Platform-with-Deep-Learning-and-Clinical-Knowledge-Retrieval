import streamlit as st
import pandas as pd
import joblib
import os
import sys
import subprocess
from datetime import datetime
import ollama # Local LLM


# --- MOCK MODEL FOR FALLBACK (Prevents app crash if .joblib file is missing) ---
class MockModel:
    """A placeholder model used when medical_risk_model.joblib is not found."""
    def __init__(self):
        # Define expected classes, mandatory for the prediction block to run
        self.classes_ = ['High', 'Low', 'Medium'] 

    def predict(self, X):
        # Always predicts 'Medium'
        return ['Medium']

    def predict_proba(self, X):
        # Returns fixed probabilities for the classes (20% High, 20% Low, 60% Medium)
        # Note: Must return a list-of-lists or numpy array compatible with the original model's output
        return [[0.2, 0.2, 0.6]]
# ----------------------------------------------------------------------------------


# ------------------------------------------------
# LLM Explanation using Ollama (llama3.2:1b)
# ------------------------------------------------
def get_llm_explanation(input_df: pd.DataFrame, pred_label: str) -> str:
    # Debug
    print("⚙️ get_llm_explanation called with:", pred_label)

    row = input_df.iloc[0].to_dict()
    # Filter and format features for the LLM prompt
    feature_text = "\n".join(f"- {k.replace('_', ' ').title()}: {v}" for k, v in row.items())

    prompt = f"""
You are a medical risk explainer.
Model predicted risk level: {pred_label}.

Patient data:
{feature_text}

Write a clear explanation:
- Why this risk level might be high/medium/low
- Mention 3–5 key contributing factors
- Provide 3 lifestyle suggestions
- Do NOT diagnose diseases
- < 160 words
"""

    try:
        response = ollama.chat(
            model="llama3.2:1b",
            messages=[
                {"role": "system", "content": "You are a careful medical assistant. Do not diagnose."},
                {"role": "user", "content": prompt},
            ],
        )

        print("✅ Ollama raw response:", response)

        msg = response.get("message", {}).get("content", "").strip()

        if not msg:
            return (
                "⚠️ Ollama returned an empty response.\n"
                "Check your VS Code terminal for full raw response."
            )

        return msg

    except Exception as e:
        print("❌ Ollama ERROR:", e)
        # Inform the user if the LLM connection fails
        return f"⚠️ Ollama Error: {e}\nEnsure your Ollama server is running and the model **llama3.2:1b** is downloaded."


# ------------------------------------------------
# Load model once (cache)
# ------------------------------------------------
@st.cache_resource
def load_model():
    model_path = "medical_risk_model.joblib"
    try:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at: {model_path}")
            
        return joblib.load(model_path)
    
    except FileNotFoundError as e:
        st.error(
            f"🛑 Model loading failed: {e}. "
            "Using a **MOCK MODEL** to keep the app running. Predictions will be fixed to 'Medium'. "
            "To use real predictions, please create this file."
        )
        # Fallback to the MockModel to prevent the app from crashing
        return MockModel()
    
    except Exception as e:
        st.error(f"🛑 An unexpected error occurred while loading the model: {e}")
        # Re-raise to stop if the error is unrecoverable (not just file missing)
        st.stop()


model = load_model()

# ------------------------------------------------
# Sidebar
# ------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Go to", ["Prediction", "Insights"])


# ------------------------------------------------
# PAGE 1 — Prediction UI
# ------------------------------------------------
if page == "Prediction":
    st.title("🩺 Medical Risk Prediction App")
    st.write("ML + Local LLM (Ollama) Explanations")

    # Layout inputs for a cleaner UI
    st.subheader("Patient Vitals and Lifestyle")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age (years)", 10, 100, 45)
        bmi = st.number_input("BMI (kg/m²)", 10.0, 60.0, 28.7)
        systolic_bp = st.number_input("Systolic BP (mmHg)", 80, 220, 130)
        diastolic_bp = st.number_input("Diastolic BP (mmHg)", 40, 150, 85)
        
    with col2:
        sex = st.selectbox("Sex", ["Male", "Female"])
        cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 400, 220)
        glucose = st.number_input("Glucose (mg/dL)", 50, 300, 150)
        alcohol_units_per_week = st.number_input("Alcohol Units per Week", 0, 50, 2)
        
    with col3:
        smoking_status = st.selectbox("Smoking Status", ["Never", "Former", "Current"])
        physical_activity_level = st.selectbox("Physical Activity", ["Low", "Medium", "High"])
        family_history = st.number_input("Family History (0=No, 1=Yes)", 0, 1, 1)
        comorbidities_count = st.number_input("Comorbidities Count", 0, 10, 1)
        medication_count = st.number_input("Medication Count", 0, 10, 1)
        symptom_score = st.slider("Symptom Score (0.0 - 5.0)", 0.0, 5.0, 2.0)
    
    
    input_df = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "systolic_bp": systolic_bp,
        "diastolic_bp": diastolic_bp,
        "cholesterol": cholesterol,
        "glucose": glucose,
        "smoking_status": smoking_status,
        "physical_activity_level": physical_activity_level,
        "family_history": family_history,
        "comorbidities_count": comorbidities_count,
        "medication_count": medication_count,
        "symptom_score": symptom_score,
        "alcohol_units_per_week": alcohol_units_per_week,
    }])

    st.subheader("Input Data Preview")
    st.dataframe(input_df)

    if st.button("🔍 Predict Risk", type="primary"):
        # The model is guaranteed to exist (either real or mock)
        pred = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]

        st.success(f"Predicted Risk Level: **{pred}**")
        
        # Display probabilities
        proba_dict = {cls: float(p) for cls, p in zip(model.classes_, proba)}
        st.json(proba_dict)

        # --------------------------
        # LLM EXPLAINER
        # --------------------------
        with st.spinner("🤖 Generating explanation via Ollama..."):
            explanation = get_llm_explanation(input_df, pred)
        
        with st.expander("🤖 View AI explanation for this prediction", expanded=True):
            st.markdown(explanation if explanation is not None else "⚠️ Explanation failed to load.")

        # Save feedback
        st.markdown("---")
        st.subheader("Feedback")
        st.markdown("_Use this section to record the actual correct diagnosis for future model retraining._")
        
        model_classes = list(model.classes_)
        try:
            default_index = model_classes.index(pred)
        except ValueError:
            default_index = 0 # Default to the first class if prediction is invalid (shouldn't happen with mock)
            
        correct_label = st.selectbox("Select CORRECT label:", model_classes, index=default_index)

        if st.button("📂 Save Feedback"):
            fb_row = input_df.copy()
            fb_row["predicted_label"] = pred
            fb_row["correct_label"] = correct_label
            fb_row["timestamp"] = datetime.now().isoformat()

            if os.path.exists("feedback.csv"):
                old = pd.read_csv("feedback.csv")
                new = pd.concat([old, fb_row], ignore_index=True)
            else:
                new = fb_row

            new.to_csv("feedback.csv", index=False)
            st.success("Feedback saved!")


# ------------------------------------------------
# PAGE 2 — Insights
# ------------------------------------------------
elif page == "Insights":
    st.title("📊 Feedback Data Insights")

    if not os.path.exists("feedback.csv"):
        st.warning("No feedback yet. Make predictions first.")
    else:
        df = pd.read_csv("feedback.csv")
        st.write(df)

        if {"predicted_label", "correct_label"}.issubset(df.columns):
            acc = (df["predicted_label"] == df["correct_label"]).mean()
            st.metric("Accuracy on Feedback Data", f"{acc*100:.2f}%")

        st.subheader("Predicted Labels")
        st.bar_chart(df["predicted_label"].value_counts())

        st.subheader("Correct Labels")
        st.bar_chart(df["correct_label"].value_counts())

        st.markdown("---")
        if st.button("♻️ Retrain using feedback"):
            st.info("The retrain function requires an executable script (`retrain.py`) that uses the feedback data to train a new model and save it as `medical_risk_model.joblib`.")
            
            p = subprocess.run([sys.executable, "retrain.py"], capture_output=True, text=True)
            
            st.subheader("Retraining Script Output:")
            st.text(p.stdout)
            
            if p.returncode == 0:
                st.success("Retrained successfully! Restart the app to load the new model.")
            else:
                st.error("Retrain failed! See error output below:")
                st.text(p.stderr)