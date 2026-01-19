from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np

# Load the pre-trained model
model = joblib.load('diabetes_prediction_model.pkl')

# Create a FastAPI app
app = FastAPI()

origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define the input data model for health indicators
class HealthData(BaseModel):
    age: float
    alcohol_consumption_per_week: float
    physical_activity_minutes_per_week: float
    diet_score: float
    sleep_hours_per_day: float
    screen_time_hours_per_day: float
    bmi: float
    waist_to_hip_ratio: float
    systolic_bp: float
    diastolic_bp: float
    heart_rate: float
    cholesterol_total: float
    hdl_cholesterol: float
    ldl_cholesterol: float
    triglycerides: float

# Define a route for prediction
@app.post("/predict")
def predict_diabetes_risk(data: HealthData):
    # Convert input data to the format expected by the model
    input_data = np.array([[
        data.age,
        data.alcohol_consumption_per_week,
        data.physical_activity_minutes_per_week,
        data.diet_score,
        data.sleep_hours_per_day,
        data.screen_time_hours_per_day,
        data.bmi,
        data.waist_to_hip_ratio,
        data.systolic_bp,
        data.diastolic_bp,
        data.heart_rate,
        data.cholesterol_total,
        data.hdl_cholesterol,
        data.ldl_cholesterol,
        data.triglycerides
    ]])
    
    # Make a prediction
    prediction = model.predict(input_data)[0]
    
    # Return the prediction as a JSON response
    return {"diabetes_risk_score": prediction}

# To run the server: uvicorn main:app --reload
