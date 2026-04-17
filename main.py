from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import os
from collections import Counter

app = FastAPI(title="Drug Prediction API")

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins (adjust for production)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models
scaler = None
model = None
scaler_error = None
model_error = None
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    scaler = joblib.load(os.path.join(BASE_DIR, "drug_scaler.pkl"))
    print("Scaler loaded successfully.")
except Exception as e:
    scaler_error = str(e)
    print(f"Warning: Could not load scaler: {e}")

try:
    model = joblib.load(os.path.join(BASE_DIR, "drug_decision_tree.pkl"))
    print("Model loaded successfully.")
except Exception as e:
    model_error = str(e)
    print(f"Warning: Could not load model: {e}")

# In-memory prediction history
prediction_history = []

class DrugInput(BaseModel):
    Age: int
    Sex: int          # 0: Female, 1: Male
    BP: int           # 0: Low, 1: Normal, 2: High
    Cholesterol: int  # 0: Normal, 1: High
    Na_to_K: float

@app.get("/")
def read_root():
    return {"message": "Welcome to the Drug Prediction API. Use /predict to make predictions."}

@app.post("/predict")
def predict_drug(data: DrugInput):
    if scaler is None or model is None:
        error_msg = f"Models not loaded properly. Scaler error: {scaler_error} | Model error: {model_error}"
        raise HTTPException(status_code=500, detail=error_msg)
    
    try:
        # Scaler was trained only on the 'Na_to_K' feature
        na_to_k_scaled = scaler.transform([[data.Na_to_K]])[0][0]
        
        # Model expects a DataFrame with specific feature names
        input_df = pd.DataFrame([{
            'Age': data.Age,
            'Sex': data.Sex,
            'BP': data.BP,
            'Cholesterol': data.Cholesterol,
            'Na_to_K': na_to_k_scaled
        }])
        
        prediction = model.predict(input_df)[0]
        
        # Map numeric classes to drug names
        drug_mapping = {0: "drugA", 1: "drugB", 2: "drugC", 3: "drugX", 4: "drugY"}
        result = drug_mapping.get(int(prediction), "Unknown")
        
        # Store in history
        sex_label = "Male" if data.Sex == 1 else "Female"
        bp_label = ["Low", "Normal", "High"][data.BP]
        chol_label = "High" if data.Cholesterol == 1 else "Normal"
        
        prediction_history.append({
            "timestamp": datetime.now().isoformat(),
            "age": data.Age,
            "sex": sex_label,
            "bp": bp_label,
            "cholesterol": chol_label,
            "na_to_k": data.Na_to_K,
            "prediction": result,
        })
        
        return {"prediction": result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

@app.get("/history")
def get_history():
    """Return all prediction history."""
    return {"history": prediction_history, "total": len(prediction_history)}

@app.get("/stats")
def get_stats():
    """Return aggregated stats of predictions."""
    if not prediction_history:
        return {"total": 0, "drug_counts": {}, "avg_age": 0, "age_by_drug": {}, "bp_by_drug": {}}
    
    drug_counts = dict(Counter(p["prediction"] for p in prediction_history))
    
    avg_age = sum(p["age"] for p in prediction_history) / len(prediction_history)
    
    # Age distribution by drug
    age_by_drug = {}
    for p in prediction_history:
        drug = p["prediction"]
        if drug not in age_by_drug:
            age_by_drug[drug] = []
        age_by_drug[drug].append(p["age"])
    age_by_drug_avg = {k: round(sum(v) / len(v), 1) for k, v in age_by_drug.items()}
    
    # BP distribution by drug
    bp_by_drug = {}
    for p in prediction_history:
        drug = p["prediction"]
        if drug not in bp_by_drug:
            bp_by_drug[drug] = {"Low": 0, "Normal": 0, "High": 0}
        bp_by_drug[drug][p["bp"]] += 1
    
    # Sex distribution
    sex_counts = dict(Counter(p["sex"] for p in prediction_history))
    
    # Na_to_K stats by drug
    nak_by_drug = {}
    for p in prediction_history:
        drug = p["prediction"]
        if drug not in nak_by_drug:
            nak_by_drug[drug] = []
        nak_by_drug[drug].append(p["na_to_k"])
    nak_by_drug_avg = {k: round(sum(v) / len(v), 2) for k, v in nak_by_drug.items()}
    
    return {
        "total": len(prediction_history),
        "drug_counts": drug_counts,
        "avg_age": round(avg_age, 1),
        "age_by_drug_avg": age_by_drug_avg,
        "bp_by_drug": bp_by_drug,
        "sex_counts": sex_counts,
        "nak_by_drug_avg": nak_by_drug_avg,
    }

@app.delete("/history")
def clear_history():
    """Clear prediction history."""
    prediction_history.clear()
    return {"message": "History cleared"}
