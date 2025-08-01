from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

from data_fetch import fetch_and_merge_data
from train_model import train_model
from predict import predict_top_k_names

app = FastAPI()

MODEL = None
LE_Y = None
ENCODERS = None
X_COLUMNS = None

class PredictionInput(BaseModel):
    job_order_type_name: str
    name: str
    top_k: int = 3

@app.post("/train")
def train():
    global MODEL, LE_Y, ENCODERS, X_COLUMNS
    df = fetch_and_merge_data()
    if df.empty:
        raise HTTPException(status_code=500, detail="Failed to fetch or merge data for training.")
    MODEL, LE_Y, ENCODERS, X_COLUMNS = train_model(df)
    return {"message": "Model trained successfully.", "num_rows": df.shape[0]}

@app.post("/predict")
def predict(data: PredictionInput):
    if MODEL is None:
        raise HTTPException(status_code=400, detail="Model not trained yet. Call /train first.")
    
    preds = predict_top_k_names(
        model=MODEL,
        le_y=LE_Y,
        encoders=ENCODERS,
        X_columns=X_COLUMNS,
        job_order_type_name=data.job_order_type_name,
        name=data.name,
        top_k=data.top_k
    )
    results = [{"first_name": n, "confidence": float(conf)} for n, conf in preds]
    return {"predictions": results}

@app.get("/")
def root():
    return {"message": "Welcome to the Job Owner Prediction API!"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)