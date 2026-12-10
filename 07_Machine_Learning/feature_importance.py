
# ==========================================
# CUSTOMER CHURN - FEATURE IMPORTANCE
# ==========================================

import pandas as pd
import joblib
from pathlib import Path

import matplotlib.pyplot as plt

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "07_Machine_Learning" / "saved_models" / "best_churn_model.pkl"

OUTPUT_DIR = BASE_DIR / "05_Visualization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load trained model
model = joblib.load(MODEL_PATH)

# Get preprocessing and classifier
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Extract importance
if hasattr(classifier, "feature_importances_"):
    importance = classifier.feature_importances_
    method = "Decision Tree Feature Importance"

elif hasattr(classifier, "coef_"):
    importance = abs(classifier.coef_[0])
    method = "Logistic Regression Coefficient Magnitudes"

else:
    raise ValueError("This model does not support feature importance.")

# Create results table
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== TOP 15 IMPORTANT FEATURES ==========")
print(importance_df.head(15).to_string(index=False))

# Save results
importance_df.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

# Plot top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Customer Features")
plt.title(method)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "08_feature_importance.png",
    dpi=300
)

plt.show()

print("\nFeature importance saved successfully!")
