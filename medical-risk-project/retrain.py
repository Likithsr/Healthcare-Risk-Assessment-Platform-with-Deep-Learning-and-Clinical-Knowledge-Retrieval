# retrain.py  -> run by Streamlit "Retrain using feedback" button

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

FEEDBACK_CSV = "feedback.csv"
MODEL_PATH = "medical_risk_model.joblib"

FEATURE_COLS = [
    "age",
    "sex",
    "bmi",
    "systolic_bp",
    "diastolic_bp",
    "cholesterol",
    "glucose",
    "smoking_status",
    "physical_activity_level",
    "family_history",
    "comorbidities_count",
    "medication_count",
    "symptom_score",
    "alcohol_units_per_week",
]

CATEGORICAL_COLS = ["sex", "smoking_status", "physical_activity_level"]

def main():
    print("📥 Loading feedback data from", FEEDBACK_CSV)
    df = pd.read_csv(FEEDBACK_CSV)

    # encode categorical columns
    df_enc = df.copy()
    for col in CATEGORICAL_COLS:
        df_enc[col] = df_enc[col].astype("category").cat.codes

    X = df_enc[FEATURE_COLS]
    y = df_enc["correct_label"].astype("category")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("🧠 Training RandomForest on feedback...")
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n📊 Evaluation on hold-out feedback:")
    print(f"Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred))

    print("\n💾 Saving model to", MODEL_PATH)
    joblib.dump(model, MODEL_PATH)
    print("\n🎉 Retrain complete!")

if __name__ == "__main__":
    main()
