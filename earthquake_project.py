# PROJECT TITLE: EARTHQUAKE MAGNITUDE PREDICTION USING RANDOM FOREST REGRESSION ON EARTHQUAKE DATASET:

# ============================================================ #
# EARTHQUAKE MAGNITUDE PREDICTION PROJECT
# ============================================================ #

# ============================================================ #
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================ #

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================ #
# 2. LOAD DATASET
# ============================================================ #

pro = pd.read_csv("earthquake_prediction.csv")

print("\nFirst 5 Rows:")
print(pro.head())

print("\nLast 5 Rows:")
print(pro.tail())

print("\nDataset Info:")
print(pro.info())

print("\nStatistical Summary:")
print(pro.describe())

# ============================================================ #
# 3. DATA CLEANING & PREPROCESSING
# ============================================================ #

# Drop unnecessary columns:
project = pro.drop(columns=['event_id', 'date', 'time_utc'])

# Fill missing numeric values with mean:
num_cols = project.select_dtypes(include=np.number).columns
project[num_cols] = project[num_cols].fillna(project[num_cols].mean())

# Fill missing categorical values with mode:
cat_cols_fill = project.select_dtypes(include='object').columns
for col in cat_cols_fill:
    project[col] = project[col].fillna(project[col].mode()[0])

# Check missing values:
print("\nMissing Values After Cleaning:")
print(project.isna().sum())

# ============================================================ #
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================ #

# HISTOGRAM:
# Magnitude Distribution
plt.figure()
plt.hist(project["magnitude"], bins=30, color='steelblue', edgecolor='black', alpha=0.8)
plt.title("Magnitude Distribution")
plt.xlabel("Magnitude")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("chart1_magnitude_histogram.png", dpi=150)
plt.show()
print("Saved: chart1_magnitude_histogram.png")

# HISTOGRAM:
# Depth Distribution
plt.figure()
plt.hist(project["depth_km"], bins=30, color='coral', edgecolor='black', alpha=0.8)
plt.title("Depth Distribution")
plt.xlabel("Depth (km)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("chart2_depth_histogram.png", dpi=150)
plt.show()
print("Saved: chart2_depth_histogram.png")

# SCATTERPLOT:
# Magnitude vs Depth
plt.figure()
plt.scatter(project["depth_km"], project["magnitude"], alpha=0.3, color='teal', s=12)
plt.title("Magnitude vs Depth")
plt.xlabel("Depth (km)")
plt.ylabel("Magnitude")
plt.grid(alpha=0.4)
plt.tight_layout()
plt.savefig("chart3_mag_vs_depth.png", dpi=150)
plt.show()
print("Saved: chart3_mag_vs_depth.png")

# BARPLOT:
# Average Magnitude by Fault Type
plt.figure()
fault_avg = project.groupby('fault_type')['magnitude'].mean().sort_values(ascending=False)
fault_avg.plot(kind='bar', color=['#2196F3', '#FF5722', '#4CAF50', '#9C27B0'], edgecolor='black')
plt.title("Average Magnitude by Fault Type")
plt.xlabel("Fault Type")
plt.ylabel("Average Magnitude")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("chart4_fault_barplot.png", dpi=150)
plt.show()
print("Saved: chart4_fault_barplot.png")

# BARPLOT:
# Average Magnitude by Tectonic Plate Boundary
plt.figure()
plate_avg = project.groupby('tectonic_plate_boundary')['magnitude'].mean()
plate_avg.plot(kind='bar', color=['#FF9800', '#03A9F4', '#8BC34A'], edgecolor='black')
plt.title("Average Magnitude by Tectonic Boundary")
plt.xlabel("Tectonic Boundary")
plt.ylabel("Average Magnitude")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("chart5_tectonic_barplot.png", dpi=150)
plt.show()
print("Saved: chart5_tectonic_barplot.png")

# ============================================================ #
# 5. FEATURE ENCODING (CATEGORICAL TO NUMERICAL)
# ============================================================ #

cat_cols = project.select_dtypes(include='object').columns.tolist()

le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    project[col] = le.fit_transform(project[col])
    le_dict[col] = le   # Save each encoder for inference later

# ============================================================ #
# 6. FEATURE SELECTION & TARGET VARIABLE
# ============================================================ #

X = project.drop("magnitude", axis=1)
y = project["magnitude"]

# ============================================================ #
# 7. TRAIN–TEST SPLIT
# ============================================================ #

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# ============================================================ #
# 8. MODEL TRAINING (RANDOM FOREST REGRESSOR)
# ============================================================ #

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42)
model.fit(X_train, y_train)

# ============================================================ #
# 9. MODEL PREDICTION
# ============================================================ #

y_pred = model.predict(X_test)

# Actual vs Predicted Table (first 10 rows)
print("\nActual vs Predicted Magnitude (first 10 rows):")
result_df = pd.DataFrame({
    "Actual Magnitude"   : y_test.values[:10],
    "Predicted Magnitude": y_pred[:10].round(2),
    "Error"              : (y_test.values[:10] - y_pred[:10]).round(2)
})
print(result_df.to_string(index=False))

# ============================================================ #
# 10. FEATURE IMPORTANCE ANALYSIS
# ============================================================ #

importances = pd.Series(
    model.feature_importances_,
    index=X.columns).sort_values(ascending=True)

colors_bar = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(importances)))
plt.figure(figsize=(10, 6))
plt.barh(importances.index, importances.values, color=colors_bar, edgecolor='grey')
plt.title("Feature Importance Affecting Earthquake Magnitude")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.savefig("chart7_feature_importance.png", dpi=150)
plt.show()
print("Saved: chart7_feature_importance.png")

print(f"\nTop 5 Most Important Features:")
for feat, score in importances.sort_values(ascending=False).head(5).items():
    print(f"  {feat:<35} {score:.4f}")

# ============================================================ #
# 11. ACTUAL VS PREDICTED SCATTER PLOT
# ============================================================ #

plt.figure(figsize=(7, 4))
plt.scatter(y_test, y_pred, alpha=0.4, color='green', s=12)
lo = min(y_test.min(), y_pred.min())
hi = max(y_test.max(), y_pred.max())
plt.plot([lo, hi], [lo, hi], 'r--', lw=1.5, label='Perfect Prediction')
plt.title("Actual vs Predicted Magnitude")
plt.xlabel("Actual Magnitude")
plt.ylabel("Predicted Magnitude")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("chart6_actual_vs_predicted.png", dpi=150)
plt.show()
print("Saved: chart6_actual_vs_predicted.png")

# ============================================================ #
# 12. MODEL PERFORMANCE EVALUATION (AT THE END)
# ============================================================ #

mae  = mean_absolute_error(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE METRICS")
print("==========================")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE) :", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R2 Score:", r2)
print("Accuracy (R2 %):", r2 * 100)

# ============================================================ #
# 13. SAVE MODEL & ENCODERS
# ============================================================ #

joblib.dump(model,   'earthquake_model.pkl')
joblib.dump(le_dict, 'earthquake_label_encoders.pkl')
joblib.dump(list(X.columns), 'earthquake_feature_columns.pkl')

print("\nModel saved as       : earthquake_model.pkl")
print("Encoders saved as    : earthquake_label_encoders.pkl")
print("Feature cols saved as: earthquake_feature_columns.pkl")

print("\nALLHUMDULLILAH!!!")
