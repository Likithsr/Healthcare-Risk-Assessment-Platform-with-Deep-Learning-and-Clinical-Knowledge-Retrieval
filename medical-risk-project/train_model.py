#
# Offline training + comparison of multiple models on medical_data.csv
# Saves the best model as medical_risk_model.joblib

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import joblib
import sys

DATA_PATH = "data/medical_data.csv"   # change if your file is elsewhere
MODEL_PATH = "medical_risk_model.joblib"
METRICS_PATH = "model_metrics.csv"

# Candidate names for the target column (risk label)
TARGET_CANDIDATES = [
    "risk_label",
    "risk_level",
    "risk",
    "outcome",
    "Outcome",
    "target",
    "Target",
    "label",
    "Label",
]

# All possible feature columns (same as in Streamlit app)
ALL_FEATURE_COLS = [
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

CATEGORICAL_COLS_BASE = ["sex", "smoking_status", "physical_activity_level"]


def main():
    print("📥 Loading dataset from", DATA_PATH)
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print(f"\n🛑 Error: File not found at {DATA_PATH}")
        print("Please ensure 'medical_data.csv' is in the 'data' directory or update DATA_PATH.")
        sys.exit(1)

    print("\nAvailable columns in CSV:")
    print(list(df.columns))

    # ---------- 1) Detect target column ----------
    target_col = None
    for cand in TARGET_CANDIDATES:
        if cand in df.columns:
            target_col = cand
            break

    if target_col is None:
        print("\n🛑 Could not find any of these as target column:")
        print(TARGET_CANDIDATES)
        print("➡ Please rename your label column to one of the above, or edit this script.")
        sys.exit(1)

    print(f"\n🎯 Using '{target_col}' as target column")

    # ---------- 2) Choose feature columns that actually exist and split data ----------
    
    # Filter features to include only those present in the loaded DataFrame and exclude the target
    feature_cols = [col for col in ALL_FEATURE_COLS if col in df.columns and col != target_col]
    
    if not feature_cols:
        print("\n🛑 No valid feature columns found in the dataset.")
        sys.exit(1)

    print("✅ Using feature columns:", feature_cols)

    # Determine numerical and categorical features based on what was kept
    numerical_cols = [col for col in feature_cols if col not in CATEGORICAL_COLS_BASE]
    categorical_cols = [col for col in feature_cols if col in CATEGORICAL_COLS_BASE]

    # Drop rows with any missing values for simplicity in this script
    df.dropna(subset=feature_cols + [target_col], inplace=True)
    
    X = df[feature_cols]
    y = df[target_col]

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTraining set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")

    # ---------- 3) Define Preprocessing (ColumnTransformer) ----------
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ],
        remainder='drop'  # Drop columns not explicitly transformed
    )

    # ---------- 4) Define Models and Pipelines ----------
    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
        'RandomForestClassifier': RandomForestClassifier(n_estimators=100, random_state=42),
        # Increase max_iter for MLP, default is often too low
        'MLPClassifier': MLPClassifier(hidden_layer_sizes=(50, 20), max_iter=500, random_state=42)
    }

    pipelines = {name: Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)]) 
                 for name, model in models.items()}

    # ---------- 5) Train, Evaluate, and Compare ----------
    results = []
    best_accuracy = 0
    best_model_name = ""
    best_pipeline = None

    print("\n🚀 Starting model training and comparison...")

    for name, pipeline in pipelines.items():
        print(f"\n--- Training {name} ---")
        try:
            # Train the pipeline
            pipeline.fit(X_train, y_train)
            
            # Predict on the test set
            y_pred = pipeline.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            print(f"Accuracy: {accuracy:.4f}")
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

            # Store results
            results.append({
                'Model': name,
                'Accuracy': accuracy,
                'Precision_Macro': report['macro avg']['precision'],
                'Recall_Macro': report['macro avg']['recall'],
                'F1_Macro': report['macro avg']['f1-score'],
            })

            # Check for best model
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model_name = name
                best_pipeline = pipeline

        except Exception as e:
            print(f"❌ Error training {name}: {e}")
            results.append({
                'Model': name,
                'Accuracy': 0.0,
                'Precision_Macro': 0.0,
                'Recall_Macro': 0.0,
                'F1_Macro': 0.0,
            })
            
    # ---------- 6) Select and Save Best Model and Metrics ----------
    if not results:
        print("\n🛑 No models were successfully trained or evaluated.")
        sys.exit(1)

    metrics_df = pd.DataFrame(results)
    metrics_df.sort_values(by='Accuracy', ascending=False, inplace=True)
    metrics_df.to_csv(METRICS_PATH, index=False)
    
    print(f"\n📝 Model metrics saved to {METRICS_PATH}:")
    print(metrics_df)

    if best_pipeline:
        print(f"\n🏆 Best model: {best_model_name} with Accuracy: {best_accuracy:.4f}")
        joblib.dump(best_pipeline, MODEL_PATH)
        print(f"💾 Best model pipeline saved to {MODEL_PATH}")
    else:
        print("\n⚠️ Could not save a best model as no model achieved a valid accuracy.")

    print("\n✅ Training complete.")

if __name__ == "__main__":
    main()