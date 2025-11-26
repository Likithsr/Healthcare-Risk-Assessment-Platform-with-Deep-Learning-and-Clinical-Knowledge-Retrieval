import joblib
import pandas as pd

# Load model
model = joblib.load("medical_risk_model.joblib")

# Example input
data = {
    "age": 45,
    "sex": "Male",
    "bmi": 29.5,
    "systolic_bp": 140,
    "diastolic_bp": 90,
    "cholesterol": 220,
    "glucose": 155,
    "smoking_status": "Never",
    "physical_activity_level": "Medium",
    "family_history": 1,
    "comorbidities_count": 1,
    "medication_count": 1,
    "symptom_score": 2.5,
    "alcohol_units_per_week": 3
}

df = pd.DataFrame([data])

prediction = model.predict(df)
print("Prediction:", prediction[0])
