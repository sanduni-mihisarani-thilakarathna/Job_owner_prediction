import numpy as np
from preprocessing.preprocess import preprocess_user_input

def get_prediction(model, le_y, encoders, X_columns, job_order_type_name, name, top_k=3):
    user_input = {
        "job_order_type_name": job_order_type_name,
        "name": name
    }
    X_input = preprocess_user_input(user_input, X_columns, encoders)
    proba = model.predict_proba(X_input)[0]
    top_indices = np.argsort(proba)[::-1][:top_k]
    top_names = le_y.inverse_transform(top_indices)
    top_confidences = proba[top_indices]
    return list(zip(top_names, top_confidences))

# Alias for FastAPI import
predict_top_k_names = get_prediction

def compare_prediction_outputs(model, le_y, encoders, X_columns, top_k=5):
    print("\n Enter values for prediction:")
    job_type = input("Enter job_order_type_name: ").strip()
    fault_name = input("Enter fault name: ").strip()

    user_input = {
        "job_order_type_name": job_type,
        "name": fault_name
    }

    print("Raw user input:", user_input)
    try:
        X_input = preprocess_user_input(user_input, X_columns, encoders)
        print("Processed input for model:", X_input)
        print("Input shape:", X_input.shape)
        proba = model.predict_proba(X_input)[0]

        # Best match (highest confidence)
        top_index = np.argmax(proba)
        predicted_name = le_y.inverse_transform([top_index])[0]
        confidence = proba[top_index]

        print("\n Best Match (Highest Confidence):")
        print(f"→ {predicted_name}: {confidence:.2f}")

        # Top-k predictions
        print(f"\n Top {top_k} Predictions:")
        top_indices = np.argsort(proba)[::-1][:top_k]
        for rank, idx in enumerate(top_indices, start=1):
            name = le_y.inverse_transform([idx])[0]
            print(f"{rank}. {name}: {proba[idx]:.2f}")

    except Exception as e:
        print(f"\n Prediction Error: {e}")

if __name__ == "__main__":
    import joblib

    # Load model and encoders
    model = joblib.load("model.joblib")
    le_y = joblib.load("le_y.joblib")
    encoders = joblib.load("encoders.joblib")
    X_columns = joblib.load("X_columns.joblib")

    compare_prediction_outputs(model, le_y, encoders, X_columns)
