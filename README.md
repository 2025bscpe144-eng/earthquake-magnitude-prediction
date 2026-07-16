# earthquake-magnitude-prediction# 🌍 Earthquake Magnitude Prediction System

An end-to-end machine learning system that predicts earthquake magnitude using 
Random Forest Regression, deployed as a Flask web application for real-time predictions.

##  Project Overview
- **Problem Type:** Regression (predicting a continuous magnitude value)
- **Model Used:** Random Forest Regression
- **Performance:** R² Score of 98.09%
- **Deployment:** Flask web application with 23 input fields

##  Workflow
1. Dataset selection and preprocessing
2. Database normalization (1NF, 2NF, 3NF) and ER diagram design (MySQL Workbench)
3. Feature engineering and label encoding
4. Model training using Random Forest Regression
5. Model serialization (`.pkl` files) for deployment
6. Flask backend development for real-time predictions
7. Frontend interface with 23 input fields for earthquake parameters

##  Results & Visualizations
- Magnitude distribution histogram
- Depth distribution histogram
- Magnitude vs Depth relationship
- Fault type analysis
- Tectonic setting analysis
- Actual vs Predicted magnitude comparison
- Feature importance ranking

*(See chart images in this repository for visual results)*

##  Project Structure
├── app.py                          # Flask application
├── earthquake_model.pkl            # Trained Random Forest model
├── earthquake_label_encoders.pkl   # Encoders for categorical features
├── earthquake_feature_columns.pkl  # Feature column reference
├── earthquake_inference.py         # Prediction logic
├── static/                         # CSS/JS assets
├── templates/                      # HTML templates
└── chart*.png                      # Result visualizations

##  Tools & Technologies
Python, Scikit-learn, Flask, MySQL, Pandas, HTML/CSS

##  How to Run
1. Clone this repository
2. Install dependencies: `pip install flask scikit-learn pandas`
3. Run: `python app.py`
4. Open the local server link in your browser

##  Team
Developed with Muhammad Talha, supervised by Dr. Bilal Ahmad
DBMS Course Project — Computer Engineering, UET Lahore (Faisalabad Campus)

##  Author
**Daniyal Nawaz**
[LinkedIn](https://linkedin.com/in/daniyal-nawaz-8a5b80410) | [GitHub](https://github.com/2025bscpe144-eng)
