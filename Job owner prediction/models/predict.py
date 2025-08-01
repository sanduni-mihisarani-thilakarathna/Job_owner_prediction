import numpy as np
from preprocessing.preprocess import preprocess_user_input

def get_prediction(model, le_y, encoders, X_columns, job_order_type_name, name, top_k=5):
    user_input = {
        "job_order_type_name": job_order_type_name,
        "name": name
    }

    X_input = preprocess_user_input(user_input, X_columns, encoders)
    proba = model.predict_proba(X_input)[0]

    top_indices = np.argsort(proba)[::-1][:top_k]
    top_predictions = []
    for rank, idx in enumerate(top_indices, start=1):
        fname = le_y.inverse_transform([idx])[0]
        top_predictions.append({
            "rank": rank,
            "first_name": fname,
            "confidence": round(proba[idx], 2)
        })

    return {
        "best_match": top_predictions[0],
        "top_k": top_predictions
    }
