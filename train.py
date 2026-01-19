# Linear Regression Model for Diabetes Prediction
# Dataset: Health and Lifestyle Data

import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Load training data from CSV
train_df = pd.read_csv('train_synthetic.csv')

# Select features for the model (normalized health indicators)
features = [
    'age', 'alcohol_consumption_per_week', 'physical_activity_minutes_per_week',
    'diet_score', 'sleep_hours_per_day', 'screen_time_hours_per_day', 'bmi',
    'waist_to_hip_ratio', 'systolic_bp', 'diastolic_bp', 'heart_rate',
    'cholesterol_total', 'hdl_cholesterol', 'ldl_cholesterol', 'triglycerides'
]

# Prepare data
X = train_df[features]
y = train_df['diagnosed_diabetes']

# Train model
model = LinearRegression()
model.fit(X, y)

# Test prediction
test_input = [[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]]
prediction = model.predict(test_input)
print(f"Test prediction (diabetes risk): {prediction[0]}")

# Save model
joblib.dump(model, 'diabetes_prediction_model.pkl')
