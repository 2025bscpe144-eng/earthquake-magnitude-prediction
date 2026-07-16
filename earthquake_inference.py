# ============================================================ #
# EARTHQUAKE MAGNITUDE PREDICTION — INFERENCE FILE
# ============================================================ #
# Run this AFTER earthquake_project.py has been run and the
# following files exist in the same folder:
#   - earthquake_model.pkl
#   - earthquake_label_encoders.pkl
#   - earthquake_feature_columns.pkl
# ============================================================ #

# ============================================================ #
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================ #

import pandas as pd
import numpy as np
import joblib

# ============================================================ #
# 2. LOAD SAVED MODEL, ENCODERS & FEATURE COLUMNS
# ============================================================ #

model    = joblib.load('earthquake_model.pkl')
le_dict  = joblib.load('earthquake_label_encoders.pkl')
features = joblib.load('earthquake_feature_columns.pkl')

print("Model loaded             : earthquake_model.pkl")
print("Encoders loaded          : earthquake_label_encoders.pkl")
print("Feature columns loaded   : earthquake_feature_columns.pkl")
print(f"\nModel expects {len(features)} features:")
print(features)

# ============================================================ #
# 3. DEFINE NEW SAMPLE(S) FOR PREDICTION
# ============================================================ #
# Fill in the values below for each new earthquake event.
# For categorical columns, use the EXACT string values
# that appear in the original dataset (case-sensitive).
# ============================================================ #

new_data = pd.DataFrame([
    {
        "latitude"               : 35.6892,
        "longitude"              : 51.3890,
        "depth_km"               : 10.0,
        "magnitude_type"         : "Mw",
        "fault_type"             : "Reverse",
        "country"                : "Iran",
        "region"                 : "Middle East",
        "nearest_city"           : "Tehran",
        "distance_to_city_km"    : 15.0,
        "seismic_station"        : "THR",
        "p_wave_velocity"        : 6.2,
        "s_wave_velocity"        : 3.6,
        "duration_seconds"       : 45.0,
        "felt_reports"           : 200,
        "max_intensity_mmi"      : 7,
        "tsunami_generated"      : "No",
        "aftershock"             : "No",
        "foreshock"              : "No",
        "ground_acceleration_gal": 120.0,
        "soil_type"              : "Rock",
        "casualties_estimate"    : 50,
        "damage_level"           : "Moderate",
        "tectonic_plate_boundary": "Collision",
    }
])

# ============================================================ #
# 4. ENCODE CATEGORICAL COLUMNS (Same as Training)
# ============================================================ #

for col, le in le_dict.items():
    if col in new_data.columns:
        # Handle unseen labels gracefully:
        new_data[col] = new_data[col].apply(
            lambda val: le.transform([val])[0]
            if val in le.classes_
            else -1   # -1 flags an unseen category
        )

# ============================================================ #
# 5. ALIGN COLUMNS WITH TRAINING FEATURE ORDER
# ============================================================ #

new_data = new_data[features]

print("\nPrepared Input for Model:")
print(new_data.T.rename(columns={0: "Value"}))

# ============================================================ #
# 6. PREDICT MAGNITUDE
# ============================================================ #

predicted_magnitude = model.predict(new_data)

# ============================================================ #
# 7. DISPLAY RESULTS
# ============================================================ #

print("\n" + "=" * 45)
print("       EARTHQUAKE MAGNITUDE PREDICTION")
print("=" * 45)
for i, mag in enumerate(predicted_magnitude):
    print(f"  Sample {i + 1}  →  Predicted Magnitude : {mag:.2f}")
print("=" * 45)

# Interpret result:
for mag in predicted_magnitude:
    if mag < 3.0:
        level = "Minor  — Usually not felt"
    elif mag < 5.0:
        level = "Light  — Felt, little damage"
    elif mag < 6.0:
        level = "Moderate — Slight damage"
    elif mag < 7.0:
        level = "Strong — Major damage possible"
    elif mag < 8.0:
        level = "Major  — Serious damage"
    else:
        level = "Great  — Devastating"
    print(f"  Richter Scale Category : {level}")

print("\nALLHUMDULLILAH!!!")
