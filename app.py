# ============================================================ #
# EARTHQUAKE MAGNITUDE PREDICTION — FLASK WEB APP
# ============================================================ #

from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# ── LOAD SAVED MODEL & ENCODERS ──────────────────────────────
model    = joblib.load('earthquake_model.pkl')
le_dict  = joblib.load('earthquake_label_encoders.pkl')
features = joblib.load('earthquake_feature_columns.pkl')
 
print("✅ Model loaded successfully!")
print(f"✅ Expecting {len(features)} features: {features}")

# ── HOME ROUTE — serves index.html ───────────────────────────
@app.route('/')
def home():
    return render_template('index.html')

# ── PREDICT ROUTE — called by frontend JS ────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Build a DataFrame from incoming JSON
        input_df = pd.DataFrame([data])

        # Encode categorical columns
        for col, le in le_dict.items():
            if col in input_df.columns:
                input_df[col] = input_df[col].apply(
                    lambda val: le.transform([val])[0]
                    if val in le.classes_ else -1
                )

        # Align column order with training
        input_df = input_df[features]

        # Predict
        magnitude = model.predict(input_df)[0]
        magnitude = round(float(magnitude), 2)

        # Richter label
        if magnitude < 2:
            label = "Micro — Not felt"
        elif magnitude < 3:
            label = "Minor — Usually not felt"
        elif magnitude < 4:
            label = "Light — Felt, little damage"
        elif magnitude < 5:
            label = "Moderate — Slight damage"
        elif magnitude < 6:
            label = "Strong — Major damage possible"
        elif magnitude < 7:
            label = "Very Strong — Serious damage"
        elif magnitude < 8:
            label = "Major — Devastating"
        else:
            label = "Great — Catastrophic"

        return jsonify({
            'success'  : True,
            'magnitude': magnitude,
            'label'    : label
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ── RUN APP ───────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True)
