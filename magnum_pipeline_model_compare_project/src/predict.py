import joblib
import numpy as np
from src.preprocess import preprocess_user_input

def predict_first_name(user_input, model_path="saved_model.pkl"):
    model, le_y, tfidf, job_type_cols = joblib.load(model_path)
    all_job_types = set(col.replace("job_type_", "") for col in job_type_cols)

    X_user = preprocess_user_input(user_input, tfidf, job_type_cols, all_job_types)
    proba = model.predict_proba(X_user)[0]

    top_index = np.argmax(proba)
    predicted_name = le_y.inverse_transform([top_index])[0]
    confidence = proba[top_index]

    top_indices = np.argsort(proba)[::-1][:5]
    top_predictions = [(le_y.inverse_transform([i])[0], proba[i]) for i in top_indices]

    return predicted_name, confidence, top_predictions
